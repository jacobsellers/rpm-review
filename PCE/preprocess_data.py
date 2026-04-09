import pandas as pd
import glob
import numpy as np

pd.options.mode.chained_assignment = None  # default='warn'
# import seaborn as sns

datapath = "data/"

all_files = glob.glob(datapath + "sub/*.csv")

all_data = pd.DataFrame()
for csv in all_files:
    frame = pd.read_csv(csv)
    all_data = pd.concat([all_data, frame])

task_data = all_data[all_data["forcedRT_resp.keys"].notna()]
task_data["PC"] = np.where(task_data["expName"] == "arrow_diag_MC_1_legacy", "MC", "MI")
task_data["rt"] = task_data["forcedRT_resp.rt"]
task_data["pt"] = task_data["rt"] - task_data["target_onset"]
task_data["PT"] = task_data["pt"] * 1000
task_data["time"] = task_data["pt"]

# task_data.to_csv("all_data.csv")

task_data["congr"] = np.where(task_data["trial_type"] == "congruent", 0.5, -0.5)
task_data["congr0"] = task_data["congr"].shift(1)
task_data["pt0"] = task_data["pt"].shift(1)
task_data["accuracy"] = task_data["trial_acc"].astype("int")
task_data["acc0"] = task_data["accuracy"].shift(1)
# drop first trial of each block for cse
# task_data = task_data[task_data['trials.thisN']!=0]

conditions2 = [
    (task_data["target_resp"] == "t") & (task_data["forcedRT_resp.keys"] == "t"),
    (task_data["target_resp"] == "t") & (task_data["forcedRT_resp.keys"] == "j"),
    (task_data["target_resp"] == "t") & (task_data["forcedRT_resp.keys"] == "u"),
    (task_data["target_resp"] == "t") & (task_data["forcedRT_resp.keys"] == "g"),
    (task_data["target_resp"] == "j") & (task_data["forcedRT_resp.keys"] == "t"),
    (task_data["target_resp"] == "j") & (task_data["forcedRT_resp.keys"] == "j"),
    (task_data["target_resp"] == "j") & (task_data["forcedRT_resp.keys"] == "u"),
    (task_data["target_resp"] == "j") & (task_data["forcedRT_resp.keys"] == "g"),
    (task_data["target_resp"] == "u") & (task_data["forcedRT_resp.keys"] == "t"),
    (task_data["target_resp"] == "u") & (task_data["forcedRT_resp.keys"] == "j"),
    (task_data["target_resp"] == "u") & (task_data["forcedRT_resp.keys"] == "u"),
    (task_data["target_resp"] == "u") & (task_data["forcedRT_resp.keys"] == "g"),
    (task_data["target_resp"] == "g") & (task_data["forcedRT_resp.keys"] == "t"),
    (task_data["target_resp"] == "g") & (task_data["forcedRT_resp.keys"] == "j"),
    (task_data["target_resp"] == "g") & (task_data["forcedRT_resp.keys"] == "u"),
    (task_data["target_resp"] == "g") & (task_data["forcedRT_resp.keys"] == "g"),
]
other_error = [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0]

habit_error = [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0]

task_data["accuracy"] = task_data["trial_acc"].astype("int")
task_data["acc0"] = task_data["accuracy"].shift(1)
task_data["other_error"] = np.select(conditions2, other_error)
task_data["habit_error"] = np.select(conditions2, habit_error)

# task_data["too_fast"]=0
# task_data["too_slow"]=0
# task_data.loc[task_data["rt"] < 1.9, "too_fast"]=1
# task_data.loc[task_data["rt"] > 2.1, "too_slow"]=1
task_data["on_time"] = np.where(task_data["ontime"] == "Ontime", 1, 0)
task_data.reset_index(inplace=True)
task_data.to_csv(datapath + "dat_all.csv")

# subject general performance info
d = {
    "participant": [],
    "date": [],
    "framerate": [],
    "session": [],
    "max_session": [],
    "session 1 PC": [],
    "PC": [],
    "ntrials": [],
    "mean_acc": [],
    "mean_late_acc600": [],
    "on_time": [],
    "max_off_time_streak": [],
}
for idx, sub in enumerate(task_data.participant.unique()):
    sub_dat0 = task_data[task_data["participant"] == sub].reset_index(drop=True)
    max_ses_sub = np.max(sub_dat0.session.unique())
    session_1_sub = sub_dat0[sub_dat0["session"] == 1].reset_index(drop=True)["PC"][0]
    for jdx, pc_cond in enumerate(sub_dat0.PC.unique()):
        sub_dat = sub_dat0[sub_dat0["PC"] == pc_cond].reset_index(drop=True)
        sub_dat2 = sub_dat[sub_dat["PT"] > 600]
        d["participant"].append(sub)
        d["session"].append(sub_dat["session"][0])
        d["max_session"].append(max_ses_sub)
        d["session 1 PC"].append(session_1_sub)
        d["PC"].append(sub_dat["PC"][0])
        d["date"].append(sub_dat["date"][0])
        d["framerate"].append(sub_dat["frameRate"][0])
        d["ntrials"].append(len(sub_dat))
        d["mean_acc"].append(round(sub_dat["accuracy"].mean(), 3))
        d["mean_late_acc600"].append(round(sub_dat2["accuracy"].mean(), 3))
        d["on_time"].append(round(sub_dat["on_time"].mean(), 3))
        # count max off time in a row
        max_streak = 0
        current_streak = 0
        for value in sub_dat["on_time"]:
            if value == 0:
                current_streak += 1
                if current_streak > max_streak:
                    max_streak = current_streak
            else:
                current_streak = 0
        d["max_off_time_streak"].append(max_streak)
sub_info0 = pd.DataFrame(d)
sub_info = sub_info0.sort_values(by=["participant", "session"]).reset_index(drop=True)
sub_info.to_csv(datapath + "sub_task_info.csv")

l = []
for i, sub in enumerate(sub_info.participant.unique()):
    if sub_info.iloc[i, :].max_off_time_streak > 20:
        l.append(sub)


filtered = task_data[task_data["on_time"] == 1]
# filtered = filtered[~filtered['participant'].isin(l)]
filtered = filtered[(0 < filtered["pt"]) & (filtered["pt"] < 1)]
# filtered['session'] = filtered['session'].replace('vertex','vtx')
filtered.to_csv(datapath + "dat_filtered.csv")

bad_acc = sub_info[sub_info["mean_late_acc600"] < 0.65].participant.unique()
completed_2_good_acc = sub_info[
    (sub_info["max_session"] == 2) & (~sub_info["participant"].isin(bad_acc))
].participant.unique()
dat_filter_subexclude = filtered[filtered.participant.isin(completed_2_good_acc)].reset_index(drop=True)

dat_filter_subexclude.to_csv(datapath + "dat_filtered_subexcluded.csv")

# 1/0
