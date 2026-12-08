"""Write a compact hardware/software summary (Table: environment)."""

import pandas as pd

from common import environment_summary, save_json, save_table


def main() -> None:
    info = environment_summary()
    save_json(info, "environment")
    save_table(pd.DataFrame(list(info.items()), columns=["Item", "Value"]), "environment",
               "Computing environment used for all experiments.", col_align="ll", size="scriptsize",
               floatfmt="g")
    print(info)


if __name__ == "__main__":
    main()
