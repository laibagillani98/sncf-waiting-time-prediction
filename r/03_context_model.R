# =============================================================================
# SNCF-Transilien waiting-time challenge: the context model (R)
# This is the script that produced the leaderboard file (public score 0.6229).
# The Python package in src/ is a port of it.
# Run from the repository root.  Needs: data.table, lightgbm.
# Running time: about 35 minutes on 2 cores (3 seeds on all training data).
# =============================================================================
suppressMessages({library(data.table); library(lightgbm)})

data_dir <- "data"
LAGS <- c("p2q0", "p3q0", "p4q0", "p0q2", "p0q3", "p0q4")
TL   <- c(12, 18, 24, 30, 36)                  # stop numbers of the test file
SEEDS <- 1:3; ROUNDS <- 2070; VALS <- -2:2; CN <- paste0("c", VALS + 2)

x  <- fread(file.path(data_dir, "x_train_final.csv"))
yy <- fread(list.files(data_dir, "^y_train.*\\.csv$", full.names = TRUE)[1])
tr <- x[, .(train, gare, date = as.IDate(date), arret, p2q0, p3q0, p4q0, p0q2, p0q3, p0q4)]
tr[, p0q0 := yy$p0q0]
tr <- unique(tr, by = c("date", "train", "gare"))
tr[, y := pmin(pmax(p0q0, -10), 10)]
te <- fread(file.path(data_dir, "x_test_final.csv")); te[, date := as.IDate(date)]; te[, ord := .I]
ys <- fread(file.path(data_dir, "y_sample_final.csv"))
glev <- sort(unique(tr$gare))

# ---- Features that exist in the training rows and in the test file alike ------
build <- function(d) {
  d <- copy(d)
  for (cc in LAGS) set(d, j = cc, value = pmin(pmax(d[[cc]], -30), 15))
  d[, group := paste(gare, arret, sep = "_")]; d[, gare_id := match(gare, glev) - 1L]; d[, rid := .I]

  # 1. other rows of the same train, 6 to 24 stops earlier (m) and later (p)
  for (o in c(-24, -18, -12, -6, 6, 12, 18, 24)) {
    pre <- paste0(if (o < 0) "m" else "p", abs(o), "_")
    nb <- d[, c("date", "train", "arret", LAGS), with = FALSE]; nb[, arret := arret - o]
    setnames(nb, LAGS, paste0(pre, LAGS)); nb <- unique(nb, by = c("date", "train", "arret"))
    d <- merge(d, nb, by = c("date", "train", "arret"), all.x = TRUE, sort = FALSE)
  }
  d[, n_before := (!is.na(m6_p2q0)) + (!is.na(m12_p2q0)) + (!is.na(m18_p2q0)) + (!is.na(m24_p2q0))]
  d[, n_after  := (!is.na(p6_p2q0)) + (!is.na(p12_p2q0)) + (!is.na(p18_p2q0)) + (!is.na(p24_p2q0))]
  d[, mid_est := (p2q0 + p6_p4q0) / 2]; d[, after_mean := (p6_p4q0 + p6_p3q0 + p6_p2q0) / 3]; d[, slope := p6_p4q0 - p2q0]

  # 2. same station, same group and whole network on that day (leave-one-out)
  d[, own := (p0q2 + p0q3 + p0q4) / 3]; d[, istl := arret %in% TL]
  for (v in VALS) set(d, j = paste0("c", v + 2), value = (d$p0q2 == v) + (d$p0q3 == v) + (d$p0q4 == v))
  sd <- d[istl == TRUE, c(.(sd_n = .N, sd_sum = sum(own)), lapply(.SD, sum)), by = .(date, gare), .SDcols = CN]
  setnames(sd, CN, paste0("S", CN))
  d <- merge(d, sd, by = c("date", "gare"), all.x = TRUE, sort = FALSE); d[is.na(sd_n), sd_n := 0L]
  d[, sd_cnt := sd_n - istl]; d[, sd_mean := ifelse(sd_cnt > 0, (sd_sum - ifelse(istl, own, 0)) / sd_cnt, NA_real_)]
  for (cn in CN) set(d, j = paste0("sd_sh_", cn), value = ifelse(d$sd_cnt > 0, (d[[paste0("S", cn)]] - ifelse(d$istl, d[[cn]], 0)) / (3 * d$sd_cnt), NA_real_))
  gd <- d[, c(.(gd_n = .N, gd_sum = sum(own), gd_p2 = sum(p2q0)), lapply(.SD, sum)), by = .(date, group), .SDcols = CN]
  setnames(gd, CN, paste0("G", CN))
  d <- merge(d, gd, by = c("date", "group"), all.x = TRUE, sort = FALSE); d[, gd_cnt := gd_n - 1L]
  d[, gd_mean := ifelse(gd_cnt > 0, (gd_sum - own) / gd_cnt, NA_real_)]; d[, gd_p2mean := ifelse(gd_cnt > 0, (gd_p2 - p2q0) / gd_cnt, NA_real_)]
  for (cn in CN) set(d, j = paste0("gd_sh_", cn), value = ifelse(d$gd_cnt > 0, (d[[paste0("G", cn)]] - d[[cn]]) / (3 * d$gd_cnt), NA_real_))
  dd <- d[istl == TRUE, .(day_mean = mean((p2q0 + p3q0 + p4q0 + p0q2 + p0q3 + p0q4) / 6), day_n = .N), by = date]
  d <- merge(d, dd, by = "date", all.x = TRUE, sort = FALSE)

  # 3. chain matching: candidates for the value of the train just before this one
  S <- d[istl == TRUE, .(date, gare, zrid = rid, q2 = p0q2, q3 = p0q3, q4 = p0q4)]
  w <- merge(d[, .(date, gare, rid, k = p0q2)], S[, .(date, gare, k = q4, cand = q2, zrid)], by = c("date", "gare", "k"), allow.cartesian = TRUE)[rid != zrid]
  wa <- w[, .(w_n = .N, w_mean = mean(cand), w_sh0 = mean(cand == 0), w_shm1 = mean(cand == -1), w_shp1 = mean(cand == 1), w_shlo = mean(cand <= -2), w_shhi = mean(cand >= 2)), by = rid]
  xy <- merge(d[, .(date, gare, rid, a = p0q3, b = p0q2)], S[, .(date, gare, a = q4, b = q3, yq2 = q2, yrid = zrid)], by = c("date", "gare", "a", "b"), allow.cartesian = TRUE)[rid != yrid]
  ya <- xy[, .(y_n = .N, y_mean = mean(yq2), y_nval = uniqueN(yq2)), by = rid]
  cz <- merge(xy[, .(date, gare, rid, yrid, k = b, yq2)], S[, .(date, gare, k = q4, yq2 = q3, cand = q2, zrid)], by = c("date", "gare", "k", "yq2"), allow.cartesian = TRUE)[zrid != rid & zrid != yrid]
  ca <- cz[, .(c_n = .N, c_mean = mean(cand), c_nval = uniqueN(cand), c_sh0 = mean(cand == 0)), by = rid]
  for (a in list(wa, ya, ca)) d <- merge(d, a, by = "rid", all.x = TRUE, sort = FALSE)
  for (cc in c("w_n", "y_n", "c_n")) set(d, which(is.na(d[[cc]])), cc, 0L)
  setorder(d, rid); d
}

# ---- Usual value of the group and of the station, from the fitting rows only ---
enc <- function(f, n) {
  gs <- f[, .(gN = .N, gmean = mean(y), gmed = median(y)), by = group]; ss <- f[, .(smean = mean(y)), by = gare]
  n <- merge(n, gs, by = "group", all.x = TRUE, sort = FALSE); n <- merge(n, ss, by = "gare", all.x = TRUE, sort = FALSE)
  n[is.na(smean), smean := mean(f$y)]; n[is.na(gN), gN := 0L]; n[gN < 30, `:=`(gmean = smean, gmed = round(smean))]
  setorder(n, rid); n
}

nbr <- function(pre) paste0(pre, "_", LAGS)
FEATURES <- c(LAGS, "arret", "gare_id", "gmean", "smean",
              unlist(lapply(c("m6", "m12", "p6", "p12"), nbr)), "sd_mean", "sd_cnt", "day_mean",
              unlist(lapply(c("m18", "m24", "p18", "p24"), nbr)), "n_before", "n_after", "mid_est", "after_mean", "slope", "gmed", "gN",
              paste0("sd_sh_", CN), "gd_cnt", "gd_mean", "gd_p2mean", paste0("gd_sh_", CN), "day_n",
              "w_n", "w_mean", "w_sh0", "w_shm1", "w_shp1", "w_shlo", "w_shhi", "y_n", "y_mean", "y_nval", "c_n", "c_mean", "c_nval", "c_sh0")
stopifnot(length(FEATURES) == 96)

mat <- function(d) { m <- as.matrix(d[, FEATURES, with = FALSE]); storage.mode(m) <- "double"; m }
params <- function(seed) list(objective = "regression_l1", learning_rate = 0.05, num_leaves = 127, min_data_in_leaf = 60,
                              feature_fraction = 0.6, bagging_fraction = 0.8, bagging_freq = 1, verbose = -1, seed = seed)

tr <- build(tr); te <- build(te)
al <- enc(tr, copy(tr)); tt <- enc(tr[, .(group, gare, y)], copy(te))
wt <- ifelse(al$arret %in% TL, 3, 1)           # rows at the test stop numbers count three times
acc <- 0
for (s in SEEDS) {
  m <- lgb.train(params(s), lgb.Dataset(mat(al), label = al$y, weight = wt, categorical_feature = "gare_id"), nrounds = ROUNDS, verbose = -1)
  acc <- acc + predict(m, mat(tt)); cat("seed", s, "done\n")
}
tt[, pred := round(acc / length(SEEDS))]; setorder(tt, ord)
out <- copy(ys); out[, p0q0 := as.integer(tt$pred)]
dir.create("submissions", showWarnings = FALSE); fwrite(out, "submissions/submission_context_r.csv")
cat("written submissions/submission_context_r.csv\n")
