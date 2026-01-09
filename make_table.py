import os, json, argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Summarize experiment metrics for paper-ready tables")
    ap.add_argument("--result_file", type=str, default="runs_hs300/results.json")
    ap.add_argument("--out_csv", type=str, default=None)
    ap.add_argument("--out_markdown", type=str, default=None)
    args = ap.parse_args()

    with open(args.result_file, "r", encoding="utf-8") as f:
        payload = json.load(f)
    res = payload["results"]

    rows = []
    for name, metrics in res.items():
        rows.append({
            "model": name,
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "mape(%)": metrics["mape_percent"],
            "r2": metrics.get("r2"),
            "directional_acc(%)": metrics.get("directional_accuracy_percent"),
            "best_lr": metrics.get("best_lr"),
        })

    df = pd.DataFrame(rows).sort_values("mae")
    out_csv = args.out_csv or os.path.join(os.path.dirname(args.result_file), "results_table.csv")
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"\nsaved csv: {out_csv}")

    if args.out_markdown:
        with open(args.out_markdown, "w", encoding="utf-8") as f:
            f.write(df.to_markdown(index=False, floatfmt=".4f"))
        print(f"saved markdown: {args.out_markdown}")


if __name__ == "__main__":
    main()
