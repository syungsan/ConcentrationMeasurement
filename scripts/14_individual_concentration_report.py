"""Export face-recognized students' concentration statistics and charts."""
from __future__ import annotations

import argparse
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference, ScatterChart, Series
from openpyxl.chart.data_source import NumDataSource, NumRef
from openpyxl.chart.error_bar import ErrorBars
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def load_predictions(db: Path, video_filter: str = "") -> tuple[pd.DataFrame, dict]:
    if not db.is_file():
        raise FileNotFoundError(db)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(predictions)")}
        required = {"video_path", "t", "score", "student_name", "situation"}
        if required - columns:
            raise ValueError(
                f"predictionsに必要な列がありません: {sorted(required - columns)}。"
                "顔認証を有効にして09_video_offline.pyで作成したログを指定してください。"
            )
        situation = (
            "COALESCE(NULLIF(situation_override, ''), situation)"
            if "situation_override" in columns else "situation"
        )
        frame = pd.read_sql_query(
            f"SELECT video_path, t, score, student_name, {situation} AS situation "
            "FROM predictions", conn,
        )
    if video_filter:
        frame = frame[frame.video_path.str.contains(video_filter, regex=False, na=False)].copy()
    selected = len(frame)
    names = frame.student_name.fillna("").astype(str).str.strip()
    named = names.ne("")
    frame["student_name"] = names
    unidentified = int((~named).sum())
    frame = frame[named].copy()
    for column in ("t", "score"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    valid = (
        np.isfinite(frame.t) & frame.t.ge(0) & np.isfinite(frame.score)
        & frame.video_path.notna() & frame.situation.notna()
    )
    invalid = int((~valid).sum())
    return frame[valid].copy(), dict(
        selected_rows=selected, unidentified_rows=unidentified, invalid_rows=invalid,
    )


def aggregate(frame: pd.DataFrame, bin_sec: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not math.isfinite(bin_sec) or bin_sec <= 0:
        raise ValueError("bin_secは正の有限値にしてください")
    data = frame.copy()
    # One vote per student and timestamp, even when multiple tracks share a name.
    moments = data.groupby(["video_path", "student_name", "t"], as_index=False).agg(
        score=("score", "mean"), prediction_rows=("score", "size"),
    )
    moments["bin_index"] = np.floor(moments.t / bin_sec).astype("int64")
    keys = ["video_path", "student_name", "bin_index"]
    bins = moments.groupby(keys, as_index=False).agg(
        mean_score=("score", "mean"), timestamps=("t", "size"),
        prediction_rows=("prediction_rows", "sum"),
    )
    bins["bin_start_sec"] = bins.bin_index * bin_sec
    bins["bin_center_sec"] = bins.bin_start_sec + bin_sec / 2
    summary = summarize(bins, ["video_path", "student_name"])
    summary["rank"] = summary.groupby("video_path")["mean_score"].rank(
        method="min", ascending=False,
    ).astype(int)
    summary = summary.sort_values(["video_path", "rank", "student_name"]).reset_index(drop=True)
    # A mixed-situation bin contributes independently to each situation present.
    sit_moments = data.groupby(
        ["video_path", "student_name", "situation", "t"], as_index=False,
    ).agg(score=("score", "mean"), prediction_rows=("score", "size"))
    sit_moments["bin_index"] = np.floor(sit_moments.t / bin_sec).astype("int64")
    sit_bins = sit_moments.groupby(
        ["video_path", "student_name", "situation", "bin_index"], as_index=False,
    ).agg(mean_score=("score", "mean"), prediction_rows=("prediction_rows", "sum"))
    situation_summary = summarize(sit_bins, ["video_path", "student_name", "situation"])
    return bins, summary, situation_summary


def summarize(bins: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return bins.groupby(keys, as_index=False).agg(
        mean_score=("mean_score", "mean"),
        std_score=("mean_score", lambda x: x.std(ddof=0)),
        min_score=("mean_score", "min"), max_score=("mean_score", "max"),
        n_bins=("mean_score", "size"), prediction_rows=("prediction_rows", "sum"),
    )


def write_table(ws, frame: pd.DataFrame) -> None:
    if len(frame) + 1 > 1048576 or len(frame.columns) > 16384:
        raise ValueError("Excelの行列数上限を超えます。--video-filterまたは--bin-secで絞ってください")
    ws.append(list(frame.columns))
    for row in frame.itertuples(index=False, name=None):
        ws.append([
            None if pd.isna(value) else value.item() if isinstance(value, np.generic) else value
            for value in row
        ])
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    ws.sheet_view.showGridLines = False
    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor="E8EDF2")
        cell.font = Font(name="Calibri", bold=True, size=10)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[1].height = 30
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Calibri", size=10)
            if isinstance(cell.value, str):
                cell.data_type = "s"
            if isinstance(cell.value, float):
                cell.number_format = "0.000"
    for index, column in enumerate(frame.columns, 1):
        ws.column_dimensions[get_column_letter(index)].width = 36 if column == "video_path" else 22


def build_workbook(output: Path, bins: pd.DataFrame, summary: pd.DataFrame,
                   situation_summary: pd.DataFrame, db: Path, bin_sec: float,
                   counts: dict, video_filter: str = "") -> None:
    wb = Workbook()
    wb.remove(wb.active)
    overview = wb.create_sheet("個人別集計")
    write_table(overview, summary)
    write_table(wb.create_sheet("状況別集計"), situation_summary)
    write_table(wb.create_sheet("時間ビン集計"), bins)
    index_rows = []
    # Keep all students in one sheet for each video timeline.
    for video_index, (video, group) in enumerate(bins.groupby("video_path", sort=True), 1):
        stats = summary[summary.video_path == video].sort_values(["rank", "student_name"])
        names = stats.student_name.tolist()
        selected = names
        subset = group[group.student_name.isin(selected)]
        wide = subset.pivot(index="bin_index", columns="student_name", values="mean_score")
        if int(wide.index.max()) - int(wide.index.min()) + 2 > 1048576:
            raise ValueError("時間ビン数がExcelの上限を超えます。--bin-secを大きくしてください")
        wide = wide.reindex(range(int(wide.index.min()), int(wide.index.max()) + 1))
        wide.index = wide.index * bin_sec + bin_sec / 2
        wide.index.name = "動画内秒（ビン中心）"
        wide = wide.reindex(columns=selected).reset_index()
        sheet_name = f"動画{video_index}"
        ws = wb.create_sheet(sheet_name)
        write_table(ws, wide)
        anchor = get_column_letter(len(wide.columns) + 2)
        chart = ScatterChart()
        chart.title = f"個人別集中度推移（{bin_sec:g}秒平均）"
        chart.x_axis.title = "動画内の時間（秒）"
        chart.y_axis.title = "集中度（score）"
        chart.scatterStyle = "line"
        chart.display_blanks = "gap"
        chart.height, chart.width = 12, 25
        chart.legend.position = "b"
        x = Reference(ws, min_col=1, min_row=2, max_row=ws.max_row)
        for col in range(2, len(wide.columns) + 1):
            series = Series(Reference(ws, min_col=col, min_row=1, max_row=ws.max_row),
                            x, title_from_data=True)
            series.marker.symbol = "circle"
            series.marker.size = 3
            series.smooth = False
            chart.series.append(series)
        ws.add_chart(chart, f"{anchor}2")
        start = len(wide.columns) + 2
        for r, row in enumerate([['個人名', '平均集中度', '標準偏差', '順位']] +
                                stats[['student_name', 'mean_score', 'std_score', 'rank']].values.tolist(), 27):
            for c, value in enumerate(row, start):
                cell = ws.cell(r, c, value)
                if isinstance(value, str):
                    cell.data_type = "s"
        comparison = BarChart()
        comparison.title = "平均集中度の順位比較（平均±1標準偏差）"
        comparison.type = "col"
        comparison.y_axis.title = "集中度（エラーバー：±1標準偏差）"
        comparison.legend = None
        comparison.height, comparison.width = 10, 25
        comparison.add_data(Reference(ws, min_col=start + 1, max_col=start + 1,
                                      min_row=27, max_row=27 + len(stats)), titles_from_data=True)
        comparison.set_categories(Reference(ws, min_col=start, min_row=28, max_row=27 + len(stats)))
        std_range = Reference(ws, min_col=start + 2, min_row=28, max_row=27 + len(stats))
        comparison.series[0].errBars = ErrorBars(
            errDir="y", errBarType="both", errValType="cust", noEndCap=False,
            plus=NumDataSource(numRef=NumRef(f=str(std_range))),
            minus=NumDataSource(numRef=NumRef(f=str(std_range))),
        )
        ws.add_chart(comparison, f"{anchor}{max(43, 30 + len(stats))}")
        index_rows.append([sheet_name, video, ", ".join(selected)])
    write_table(wb.create_sheet("グラフ索引"), pd.DataFrame(index_rows, columns=["sheet", "video_path", "students"]))
    notes = [
        ("目的", "顔認証で特定された個人ごとの集中度の推移・平均・ばらつきを比較します。"),
        ("入力DB", str(db.resolve())), ("動画フィルター", video_filter or "全動画"),
        ("個人の識別", "student_nameが同じ行を同一人物として集計。track_idやstable_idでは個人を推定しません。同姓同名は顔登録時に区別してください。"),
        ("対象", "名前が空欄・NULLの未認証行、非有限スコア・時刻、負の時刻、動画・状況が欠落した行は除外。名前の過去行への補完はしません。"),
        ("時間集計", f"動画先頭を0秒とする{bin_sec:g}秒ビン。同一人物・同一時刻の重複検出を平均してからビン内を平均します。scoreを使用し丸め・クリップはしません。"),
        ("平均集中度", "動画・個人別の有効ビン平均の単純平均。検出行数による重み付けはせず、欠測ビンは除外します。"),
        ("順位（rank）", "動画ごとに丸め前の平均集中度が高い順で順位を付けます。同点は同順位とし、次の順位を飛ばします（例：1位・1位・3位）。同順位内は名前順。個人別集計と動画内の比較表に順位を表示し、グラフも順位順に並べます。観測されたスコアの順位であり、生徒の能力の順位ではありません。"),
        ("標準偏差", "有効ビン平均の母標準偏差（ddof=0）。1ビンのみなら0。平均と同じ単位で、時間的なばらつきを表し、推定の信頼区間ではありません。"),
        ("列の意味", "mean_score=平均、std_score=標準偏差、min_score/max_score=ビン平均の最小/最大、n_bins=有効ビン数、prediction_rows=元の予測行数。timestamps=重複をまとめた時刻数。"),
        ("グラフ", "1動画につき1シートで全員を表示。横軸はビン中心秒、欠測は空欄で線を切断。動画間の時間軸は結合しません。グラフ索引から対象動画と人物を確認できます。"),
        ("比較グラフのエラーバー", "棒の高さは平均集中度、上下のエラーバーは平均±1標準偏差です。個人ごとの時間的なばらつきを表します。標準誤差や平均の信頼区間ではありません。標準偏差0の場合、エラーバーの長さは0です。"),
        ("状況別集計", "状況ごとに同じ手順で集計。situation_overrideがあれば優先します。混合ビンは状況ごとに数えるため、状況別ビン数の合計は全体と一致しない場合があります。"),
        ("比較上の注意", "全体集計にはAB等を含む全状況を含めます。状況による標準化は行いません。観測時間や授業構成の違い、顔認証誤りの影響があるため、状況別結果と有効ビン数も確認してください。"),
    ] + [(key, value) for key, value in counts.items()]
    readme = wb.create_sheet("README")
    write_table(readme, pd.DataFrame(notes, columns=["項目", "説明"]))
    readme.column_dimensions['B'].width = 100
    for row in readme.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="center")
        readme.row_dimensions[row[0].row].height = 46
    output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="顔認証済みの個人別集中度をExcelで比較します")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-filter", default="", help="動画パスの部分一致（任意）")
    parser.add_argument("--bin-sec", type=float, default=5., help="集計幅（秒、既定5）")
    args = parser.parse_args()
    if not math.isfinite(args.bin_sec) or args.bin_sec <= 0:
        parser.error("--bin-secは正の有限値にしてください")
    if args.output.suffix.lower() != '.xlsx' or args.output.resolve() == args.db.resolve():
        parser.error("--outputには入力DBとは異なる.xlsxファイルを指定してください")
    frame, counts = load_predictions(args.db, args.video_filter)
    if frame.empty:
        parser.error(f"条件に合う顔認証済みの有効な予測行がありません: {counts}")
    bins, summary, situations = aggregate(frame, args.bin_sec)
    build_workbook(args.output, bins, summary, situations, args.db, args.bin_sec, counts, args.video_filter)
    print(f"Saved workbook: {args.output.resolve()}")
    print(f"人物数: {frame.student_name.nunique()}, 動画数: {frame.video_path.nunique()}, 除外: {counts}")


if __name__ == "__main__":
    main()
