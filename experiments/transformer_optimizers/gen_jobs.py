"""python gen_jobs.py RULE STEPS WIDTHS OPT[,OPT...] > jobs.txt: one line per run, 'ID OPT N RULE LOG2LR SEED STEPS'.
At the base width 64 the rules coincide, so only 'sp' runs there."""
import sys
GRID = {"adam": range(-15, -2), "sgdm": range(-8, 5), "lion": range(-17, -4), "adafactor": range(-13, 0),
        "lamb": range(-13, 0), "rmsprop": range(-15, -2), "adagrad": range(-10, 3), "ademamix": range(-16, -3),
        "adopt": range(-15, -2), "sfadamw": range(-14, -1), "prodigy": range(-6, 7), "muon": range(-12, 1)}
if __name__ == "__main__":
    rule, steps = sys.argv[1], int(sys.argv[2])
    widths, opts = [int(w) for w in sys.argv[3].split(",")], sys.argv[4].split(",")
    for opt in opts:
        for n in widths:
            if rule == "autop" and n == 64:
                continue
            for e in GRID[opt]:
                for seed in (0, 1):
                    print(f"{opt}.{n}.{rule}.{e}.{seed} {opt} {n} {rule} {e} {seed} {steps}")
