#!/usr/bin/env python3

import argparse
import os
import re
import sys
from typing import List, Optional, Tuple

import pandas as pd
import matplotlib

# Use a non-interactive backend suitable for headless environments
matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "font.size": 14,
        "axes.titlesize": 20,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "figure.titlesize": 20,
        "lines.linewidth": 3,
    }
)
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick


def ensure_directory(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def detect_x_axis_column(columns: List[str]) -> Optional[str]:
    preferred_order = [
        "step",
        "steps",
        "epoch",
        "epochs",
        "iteration",
        "iter",
        "global_step",
        "time",
        "t",
        "index",
        "sample",
        "frame",
        "episode",
        "x",
    ]
    lowered = {c.lower(): c for c in columns}
    for candidate in preferred_order:
        if candidate in lowered:
            return lowered[candidate]
    return None


def sanitize_filename(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.\-]+", "_", name.strip())
    name = re.sub(r"_+", "_", name)
    return name.strip("._-") or "unnamed"


def plot_sheet_combined(
    df: pd.DataFrame,
    output_dir: str,
    sheet_name: Optional[str] = None,
    x_axis_override: Optional[str] = None,
) -> Optional[str]:
    # Drop completely empty columns
    df = df.dropna(axis=1, how="all")

    # Choose x-axis column
    x_col: Optional[str] = x_axis_override
    if x_col is None:
        x_col = detect_x_axis_column(list(df.columns))

    if x_col is not None and x_col not in df.columns:
        x_col = None

    # Coerce non-numeric columns (except x) where possible to widen plotting coverage
    for col in df.columns:
        if col == x_col:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            coerced = pd.to_numeric(df[col], errors="coerce")
            if coerced.notna().any():
                df[col] = coerced

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    series_cols = [c for c in numeric_cols if c != x_col]
    if not series_cols:
        return None

    # x values
    if x_col is not None:
        x_values = df[x_col]
        x_label = x_col
    else:
        x_values = df.index
        x_label = "index"

    plt.figure(figsize=(12, 7))
    for col in series_cols:
        # Align x and y for this series and drop rows where y is NaN
        if x_col is not None:
            aligned = df[[x_col, col]].dropna()
            x_plot = aligned[x_col]
            y_plot = aligned[col]
        else:
            # when using index, just drop NaNs from the series and take corresponding index
            y_plot = df[col].dropna()
            x_plot = y_plot.index
        if y_plot.empty:
            continue
        plt.plot(x_plot, y_plot, label=col)

    title = sheet_name if sheet_name else "Combined"
    plt.title(f"All metrics [{title}]")
    plt.xlabel(x_label)
    plt.ylabel("value")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend(loc="best")
    plt.tight_layout()

    sheet_prefix = f"{sanitize_filename(sheet_name)}_" if sheet_name else ""
    filename = f"{sheet_prefix}combined_lines.png"
    out_path = os.path.join(output_dir, filename)
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def plot_sheet_combined_filtered(
    df: pd.DataFrame,
    output_dir: str,
    sheet_name: Optional[str],
    x_axis_override: Optional[str],
    include_predicate,  # callable(col_name: str) -> bool
    title_suffix: str,
    filename_suffix: str,
) -> Optional[str]:
    # Drop completely empty columns
    df = df.dropna(axis=1, how="all")

    # Determine x-axis
    x_col: Optional[str] = x_axis_override
    if x_col is None:
        x_col = detect_x_axis_column(list(df.columns))
    if x_col is not None and x_col not in df.columns:
        x_col = None

    # Coerce to numeric where possible for all non-x columns
    for col in df.columns:
        if col == x_col:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            coerced = pd.to_numeric(df[col], errors="coerce")
            if coerced.notna().any():
                df[col] = coerced

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    series_cols = [c for c in numeric_cols if c != x_col and include_predicate(c)]
    if not series_cols:
        return None

    # Prepare x
    if x_col is not None:
        x_label = x_col
    else:
        x_label = "index"

    plt.figure(figsize=(12, 7))
    for col in series_cols:
        if x_col is not None:
            aligned = df[[x_col, col]].dropna()
            x_plot = aligned[x_col]
            y_plot = aligned[col]
        else:
            y_plot = df[col].dropna()
            x_plot = y_plot.index
        if y_plot.empty:
            continue
        plt.plot(x_plot, y_plot, label=col, linewidth=2)

    # Fixed titles per request
    if filename_suffix == "train_lines":
        plt.title("Train Accuracy")
    elif filename_suffix == "test_lines":
        plt.title("Test Accuracy")
    else:
        title = sheet_name if sheet_name else "Sheet"
        plt.title(f"{title} - {title_suffix}")
    plt.xlabel(x_label)
    plt.ylabel("Accuracy")
    # format y-axis as percentages
    ax = plt.gca()
    # Determine if values look like 0-1; if so, format as 0-100%
    ymin, ymax = ax.get_ylim()
    # Use PercentFormatter with 1.0 for 0-1 scale, else 100 for 0-100 scale
    # We infer from data; most ML accuracies are 0-1. If ymax <= 1.5, treat as 0-1.
    if ymax <= 1.5:
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    else:
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100.0))
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend(loc="best")
    plt.tight_layout()

    sheet_prefix = f"{sanitize_filename(sheet_name)}_" if sheet_name else ""
    filename = f"{sheet_prefix}combined_{filename_suffix}.png"
    out_path = os.path.join(output_dir, filename)
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def plot_sheet(
    df: pd.DataFrame,
    output_dir: str,
    sheet_name: Optional[str] = None,
    x_axis_override: Optional[str] = None,
) -> List[Tuple[str, str]]:
    outputs: List[Tuple[str, str]] = []

    # Drop completely empty columns
    df = df.dropna(axis=1, how="all")

    # Choose x-axis column
    x_col: Optional[str] = x_axis_override
    if x_col is None:
        x_col = detect_x_axis_column(list(df.columns))

    # If chosen x is not in df, unset it
    if x_col is not None and x_col not in df.columns:
        x_col = None

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    # If there are no numeric columns, try to coerce all but x to numeric where possible
    if not numeric_cols:
        for col in df.columns:
            if col == x_col:
                continue
            coerced = pd.to_numeric(df[col], errors="coerce")
            if coerced.notna().any():
                df[col] = coerced
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    # Fallback x as index if needed
    x_values = None
    x_label = None
    if x_col is not None:
        x_values = df[x_col]
        x_label = x_col
    else:
        x_values = df.index
        x_label = "index"

    # Plot each numeric column except x
    for col in numeric_cols:
        if col == x_col:
            continue
        series = df[col].dropna()
        if series.empty:
            continue

        # Align x and y by index if different drops occurred
        y_values = series
        aligned = pd.DataFrame({"x": x_values, "y": y_values}).dropna()
        if aligned.empty:
            continue

        plt.figure(figsize=(10, 6))
        plt.plot(aligned["x"], aligned["y"], linewidth=2)
        title_parts = [col]
        if sheet_name:
            title_parts.append(f"[{sheet_name}]")
        plt.title(" ".join(title_parts))
        plt.xlabel(x_label)
        plt.ylabel("Accuracy")
        ax = plt.gca()
        ymin, ymax = ax.get_ylim()
        if ymax <= 1.5:
            ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
        else:
            ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100.0))
        plt.grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()

        sheet_prefix = f"{sanitize_filename(sheet_name)}_" if sheet_name else ""
        filename = f"{sheet_prefix}line_{sanitize_filename(col)}.png"
        out_path = os.path.join(output_dir, filename)
        plt.savefig(out_path, dpi=150)
        plt.close()
        outputs.append((col, out_path))

    return outputs


def read_input_file(input_path: str, sheet: Optional[str]) -> List[Tuple[str, pd.DataFrame]]:
    ext = os.path.splitext(input_path)[1].lower()
    frames: List[Tuple[str, pd.DataFrame]] = []

    if ext in [".csv", ".txt", ".tsv"]:
        sep = "," if ext == ".csv" else ("\t" if ext == ".tsv" else None)
        df = pd.read_csv(input_path, sep=sep)
        frames.append((os.path.basename(input_path), df))
    elif ext in [".xlsx", ".xlsm", ".xls"]:
        if sheet:
            df = pd.read_excel(input_path, sheet_name=sheet, engine="openpyxl")
            frames.append((sheet, df))
        else:
            book = pd.read_excel(input_path, sheet_name=None, engine="openpyxl")
            for sh_name, sh_df in book.items():
                frames.append((sh_name, sh_df))
    else:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Use CSV/TSV or Excel (.xlsx/.xlsm/.xls)."
        )

    return frames


def main() -> None:
    # Resolve defaults relative to this script's directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_input = os.path.join(script_dir, "GAN_and_upsampling.xlsx")
    default_output_dir = os.path.join(script_dir, "plots")

    parser = argparse.ArgumentParser(
        description=(
            "Generate line plots for each numeric column in a CSV/TSV/Excel file. "
            "If an x-axis column such as 'step' or 'epoch' exists, it will be used; "
            "otherwise the row index will be used."
        )
    )
    parser.add_argument(
        "--input",
        default=default_input,
        help=(
            "Path to input file (CSV/TSV/XLSX). Defaults to 'GAN_and_upsampling.xlsx' "
            "located next to this script."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=default_output_dir,
        help="Directory to save generated plots. Defaults to 'plots' next to this script.",
    )
    parser.add_argument(
        "--sheet",
        default=None,
        help="Optional sheet name to read (for Excel files). If omitted, all sheets are processed.",
    )
    parser.add_argument(
        "--x",
        dest="x_col",
        default=None,
        help="Optional explicit x-axis column name to use.",
    )
    parser.add_argument(
        "--mode",
        choices=["combined", "combined_split", "separate"],
        default="combined",
        help=(
            "Plot mode. 'combined' creates one plot per sheet with all series. "
            "'combined_split' creates two plots per sheet: Train-only and Test-only. "
            "'separate' creates one plot per numeric column."
        ),
    )

    args = parser.parse_args()

    input_path = os.path.abspath(args.input)
    if not os.path.exists(input_path):
        print(f"Input file not found: {input_path}")
        sys.exit(1)
    output_dir = os.path.abspath(args.output_dir)
    ensure_directory(output_dir)

    frames = read_input_file(input_path, args.sheet)

    if args.mode == "combined":
        generated_paths: List[str] = []
        for sheet_name, df in frames:
            out_path = plot_sheet_combined(
                df=df,
                output_dir=output_dir,
                sheet_name=sheet_name,
                x_axis_override=args.x_col,
            )
            if out_path:
                generated_paths.append(out_path)

        if not generated_paths:
            print("No plots were generated (no numeric columns found).")
        else:
            print("Generated combined plots:")
            for path in generated_paths:
                print(f" - {path}")
    elif args.mode == "combined_split":
        generated_paths: List[str] = []
        for sheet_name, df in frames:
            train_path = plot_sheet_combined_filtered(
                df=df,
                output_dir=output_dir,
                sheet_name=sheet_name,
                x_axis_override=args.x_col,
                include_predicate=lambda c: "train" in c.lower(),
                title_suffix="Combined Train",
                filename_suffix="train_lines",
            )
            test_path = plot_sheet_combined_filtered(
                df=df,
                output_dir=output_dir,
                sheet_name=sheet_name,
                x_axis_override=args.x_col,
                include_predicate=lambda c: "test" in c.lower(),
                title_suffix="Combined Test",
                filename_suffix="test_lines",
            )
            if train_path:
                generated_paths.append(train_path)
            if test_path:
                generated_paths.append(test_path)

        if not generated_paths:
            print("No plots were generated (no matching Train/Test numeric columns found).")
        else:
            print("Generated split combined plots:")
            for path in generated_paths:
                print(f" - {path}")
    else:
        total_outputs: List[Tuple[str, str]] = []
        for sheet_name, df in frames:
            outputs = plot_sheet(
                df=df,
                output_dir=output_dir,
                sheet_name=sheet_name,
                x_axis_override=args.x_col,
            )
            total_outputs.extend(outputs)

        if not total_outputs:
            print("No plots were generated (no numeric columns found).")
        else:
            print("Generated plots:")
            for col, path in total_outputs:
                print(f" - {col}: {path}")


if __name__ == "__main__":
    main()
