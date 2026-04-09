import pandas as pd
import glob
import numpy as np


def find_bad_sub(dat):
    bad_sub = []
    participants = dat.participant.unique()
    for i, sub in enumerate(participants):
        dat_sub = dat[dat.participant == sub]
        dat_sub700 = dat[dat.PT > 750]
        ontime_perc = dat_sub["ontime"].mean()
        late_acc = dat_sub700["accuracy"].mean()
        if ontime_perc < 0.3 or late_acc < 0.7:
            bad_sub.append(sub)
    return dat, len(participants), len(participants) - len(bad_sub)


dirs = ["../simon_flanker/dat/", "../simon_flanker/dat/", "../CSE/dat/", "../PCE/dat/"]
dat_fl = pd.read_csv(f"{dirs[0]}dat_flanker.csv")
dat_si = pd.read_csv(f"{dirs[1]}dat_simon.csv")
dat_cse = pd.read_csv(f"{dirs[2]}dat_excluded_fps_timing_arrow_diag.csv")
dat_pce = pd.read_csv(f"{dirs[3]}dat_filtered_subexcluded.csv")

dat_fl = dat_fl[dat_fl["AGE_GROUP"] == "YA"]
dat_fl["time"] = dat_fl["PT"] / 1000

dat_fl.rename(columns={"ontime": "ontime_verbose", "ontime100": "ontime"}, inplace=True)

dat_si.rename(columns={"on_time": "ontime"}, inplace=True)

dat_cse.rename(columns={"on_time": "ontime", "ontime": "ontime_verbose"}, inplace=True)

dat_pce.rename(columns={"on_time": "ontime", "ontime": "ontime_verbose"}, inplace=True)


dats = {"flanker": dat_fl, "simon": dat_si, "cse": dat_cse, "pce": dat_pce}


for i, (name, dat) in enumerate(dats.items()):
    dat_new = dat.copy()
    if name == "simon":
        bs, p_all, p_gs = find_bad_sub(dat_new)
        dat_new = dat_new[~dat_new.participant.isin(bs)]

        print(f"N {name} subs before exclude: {p_all}")
        print(f"N {name} subs after exclude: {p_gs}")
    else:
        print(f"N {name} sub: {len(dat_new.participant.unique())}")

    col_list = ["participant", "PT", "time", "accuracy", "ontime", "congr"]
    if name == "cse":
        dat_new = dat_new[dat_new["acc0"] == 1]
        dat_new["congr0"] = dat_new["congr0"] * -1
        col_list.append("congr0")
    if name == "pce":
        dat_new["pc0"] = np.where(dat_new["PC"] == "MI", 0.5, -0.5)
        dat_new = dat_new[dat_new["other_error"] != 1]
        col_list.append("pc0")
        col_list.append("PC")
        col_list.append("pc_type")
        col_list.append("session")

    dat_new = dat_new[col_list]
    dat_final = dat_new[dat_new["ontime"] == 1].reset_index(drop=True)

    if name == "pce":
        dat_final_ind = dat_final[dat_final["pc_type"] == "inducer"].reset_index(drop=True)
        dat_final_dia = dat_final[dat_final["pc_type"] == "diagnostic"].reset_index(drop=True)

        dat_final_ind.to_csv(f"{dirs[i]}dat_{name}_inducer_filtered_subexcluded_modelready.csv")
        dat_final_dia.to_csv(f"{dirs[i]}dat_{name}_diagnostic_filtered_subexcluded_modelready.csv")
    else:
        dat_final.to_csv(f"{dirs[i]}dat_{name}_filtered_subexcluded_modelready.csv")
