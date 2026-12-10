"""Constants shared by every module: column names, clipping limits, model settings."""

# The six lag columns that come with the data.
#   p2q0, p3q0, p4q0 : the SAME train, 2 / 3 / 4 stops earlier
#   p0q2, p0q3, p0q4 : the 2nd / 3rd / 4th EARLIER train at the same station
TRAIN_LAGS = ["p2q0", "p3q0", "p4q0"]
STATION_LAGS = ["p0q2", "p0q3", "p0q4"]
LAGS = TRAIN_LAGS + STATION_LAGS

TARGET = "p0q0"                      # planned minus actual waiting time, whole minutes
ROW_KEY = ["date", "train", "gare"]  # identifies one row
TRAIN_KEY = ["date", "train", "arret"]  # identifies one stop of one train run

# Stop numbers that make up 99.9 % of the test file.  Holdout rows at these
# stops are called "test-like" and are the rows every model is judged on.
TEST_STOPS = [12, 18, 24, 30, 36]

LAG_CLIP = (-30, 15)                 # lags are clipped to this range
TARGET_CLIP = (-10, 10)              # target is clipped for fitting only, never for scoring
HOLDOUT_DAYS = 18                    # the last 18 training days are the holdout
MIN_GROUP_ROWS = 30                  # below this a group falls back to its station
BIG_GROUP_ROWS = 500                 # a group needs this many rows for its own forest

# The test file holds rows of one train 6 stops apart, so these are the offsets
# at which another row of the same train can exist.
NEIGHBOUR_OFFSETS = [-24, -18, -12, -6, 6, 12, 18, 24]

# LightGBM settings.  "fast" is for quick comparisons, "tuned" is the final model.
LGB_FAST = dict(objective="regression_l1", learning_rate=0.1, num_leaves=63,
                min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, verbose=-1)
LGB_FAST_ROUNDS = 600

LGB_TUNED = dict(objective="regression_l1", learning_rate=0.05, num_leaves=127,
                 min_data_in_leaf=60, feature_fraction=0.6, bagging_fraction=0.8,
                 bagging_freq=1, verbose=-1)
LGB_TUNED_ROUNDS = 1800              # on the fit part; scaled up by 15 % on all data
TEST_STOP_WEIGHT = 3.0               # weight of rows at the test stop numbers
