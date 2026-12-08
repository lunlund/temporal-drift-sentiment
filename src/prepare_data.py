"""Stream the raw JSONL.GZ file and build balanced P1/P2/P3 CSVs.

Steps: stream -> keep rating/text/timestamp -> assign period + label
-> filter 5-500 words -> reservoir sample per (period, label)
-> dedupe -> sample PER_CLASS each -> save P1.csv, P2.csv, P3.csv, all_periods.csv
"""


def main():
    # TODO
    pass


if __name__ == "__main__":
    main()
