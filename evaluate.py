"""Run all three experiments, preserving their separate tables and figures."""
from experiment_tools import FIELDS, options, run, write_csv
import experiment1_rotation as rotation
import experiment2_occlusion as occlusion
import experiment3_update as update
from overview import figures


def main():
    args = options(__doc__)
    rows, summary = [], {}
    for experiment in (rotation, occlusion, update):
        seed_rows, grouped = run(experiment.NAME, experiment.measure, experiment.plot, args)
        rows.extend(seed_rows)
        summary.update(grouped)
    write_csv(args.out/"by_seed.csv",["seed",*FIELDS,"value"],rows)
    write_csv(args.out/"summary.csv",[*FIELDS,"mean","sd_across_seeds"],
              ((*k,*v) for k,v in summary.items()))
    figures(summary,args.out)


if __name__ == "__main__":
    main()

