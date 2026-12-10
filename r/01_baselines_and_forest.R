# =============================================================================
# SNCF-Transilien waiting-time challenge: baselines, per-group models and the forest (R)
# Run from the repository root.
# Run from top to bottom. Each step prints a number and the value to expect.
# Small differences in the third decimal are normal for random forests on
# another computer.
# Needs: data.table, ranger.  Optional (step 7): lightgbm.
#   install.packages(c("data.table", "ranger", "lightgbm"))
# Running time: about 5 to 15 minutes on a laptop.
# =============================================================================

library(data.table)
library(ranger)

# ---- 0. Where the four CSV files are ----------------------------------------
data_dir  <- "data"                         # folder that holds the CSV files
f_xtrain  <- "x_train_final.csv"
f_ytrain  <- "y_train_final_j5KGWWK.csv"
f_xtest   <- "x_test_final.csv"
f_ysample <- "y_sample_final.csv"

LAGS <- c("p2q0", "p3q0", "p4q0", "p0q2", "p0q3", "p0q4")
TEST_STOPS <- c(12, 18, 24, 30, 36)        # stop numbers found in the test file
show <- function(label, value, expected) {
  cat(sprintf("%-58s %10s   (expected %s)\n", label, format(value), expected))
}
mae <- function(pred, truth) round(mean(abs(pred - truth)), 3)

# ---- 1. Load the data and check it ------------------------------------------
cat("\n== 1. Data checks ==\n")
x <- fread(file.path(data_dir, f_xtrain))
y <- fread(file.path(data_dir, f_ytrain))
train <- x[, .(train, gare, date = as.IDate(date), arret,
               p2q0, p3q0, p4q0, p0q2, p0q3, p0q4)]
train[, p0q0 := y$p0q0]
show("training rows in the file", nrow(train), "667264")
train <- unique(train, by = c("date", "train", "gare"))   # drop duplicate rows
show("training rows after removing duplicates", nrow(train), "667237")
show("stations", uniqueN(train$gare), "84")
show("training days", uniqueN(train$date), "91")
show("missing values", sum(is.na(train)), "0")

# Lag check: p2q0 must equal the p0q0 of the same train two stops earlier
for (k in 2:4) {
  back <- train[, .(date, train, arret = arret + k, p0q0_back = p0q0)]
  chk  <- merge(train, back, by = c("date", "train", "arret"))
  show(sprintf("p%dq0 equals p0q0 %d stops earlier: share of %d rows", k, k, nrow(chk)),
       round(mean(chk[[paste0("p", k, "q0")]] == chk$p0q0_back), 4), "1")
}

# ---- 2. Preparation, time split and the two baselines ------------------------
cat("\n== 2. Baselines ==\n")
for (cc in LAGS) set(train, j = cc, value = pmin(pmax(train[[cc]], -30), 15))  # clip lags
train[, y := pmin(pmax(p0q0, -10), 10)]              # clipped target, used for fitting only
train[, group := paste(gare, arret, sep = "_")]      # station + stop number

days   <- sort(unique(train$date))
cutoff <- days[length(days) - 17]                    # last 18 days = holdout
fit    <- train[date <  cutoff]
hold   <- train[date >= cutoff]
show("fit rows", nrow(fit), "536771")
show("holdout rows", nrow(hold), "130466")
hold[, testlike := arret %in% TEST_STOPS]

# Median table: group median if the group has 30+ fit rows, else station median
add_group_stats <- function(fit_dt, new_dt) {
  gs <- fit_dt[, .(gN = .N, gmed = median(y), gmean = mean(y)), by = group]
  ss <- fit_dt[, .(smed = median(y), smean = mean(y)), by = gare]
  new_dt <- merge(new_dt, gs, by = "group", all.x = TRUE, sort = FALSE)
  new_dt <- merge(new_dt, ss, by = "gare",  all.x = TRUE, sort = FALSE)
  new_dt[is.na(smed), `:=`(smed = median(fit_dt$y), smean = mean(fit_dt$y))]
  new_dt[is.na(gN), gN := 0L]
  new_dt[gN < 30, `:=`(gmed = smed, gmean = smean)]
  new_dt
}
fit  <- add_group_stats(fit, fit)
hold <- add_group_stats(fit[, .(group, gare, y)], hold)
hold[, pred_median := round(gmed)]

show("always 0, all holdout rows", mae(0, hold$p0q0), "0.866")
show("always 0, test-like rows", mae(0, hold[testlike == TRUE]$p0q0), "0.929")
show("median table, all holdout rows", mae(hold$pred_median, hold$p0q0), "0.666")
show("median table, test-like rows", mae(hold[testlike == TRUE]$pred_median, hold[testlike == TRUE]$p0q0), "0.713")

# ---- 3. The largest group, step by step --------------------------------------
cat("\n== 3. Largest group ==\n")
sizes   <- fit[, .N, by = group][order(-N)]
big     <- sizes[N >= 500, group]
show("groups in the fit data", nrow(sizes), "1477")
show("big groups (500+ fit rows)", length(big), "293")
g_name  <- sizes$group[1]
g_fit   <- fit[group == g_name]
g_hold  <- hold[group == g_name]
show("largest group", g_name, "JLR_12")
show("its fit rows / holdout rows", paste(nrow(g_fit), nrow(g_hold)), "5205 1301")

# Median class: the first value at which the running probability reaches 50%
median_class <- function(model, newdata, levels_y) {
  P  <- predict(model, newdata)$predictions[, as.character(levels_y), drop = FALSE]
  cs <- P
  for (j in 2:ncol(cs)) cs[, j] <- cs[, j - 1] + P[, j]
  levels_y[max.col(cs >= 0.5 - 1e-9, ties.method = "first")]
}
fit_forest_class <- function(d, features, trees = 200, node = 20, ...) {
  lv <- sort(unique(d$y))
  dd <- as.data.frame(d[, c("y", features), with = FALSE])
  dd$y <- factor(dd$y, levels = lv)
  list(model = ranger(y ~ ., dd, num.trees = trees, min.node.size = node,
                      probability = TRUE, seed = 1, ...), levels = lv)
}

d_fit <- as.data.frame(g_fit[, c("y", LAGS), with = FALSE])
m_simple <- lm(y ~ p2q0, d_fit)
m_linear <- lm(y ~ ., d_fit)
m_forest <- ranger(y ~ ., d_fit, num.trees = 300, min.node.size = 20,
                   importance = "permutation", seed = 1)
m_class  <- fit_forest_class(g_fit, LAGS)
print(summary(m_linear)$coefficients)                 # stars: see summary(m_linear)
cat("forest importance:\n"); print(round(sort(m_forest$variable.importance, decreasing = TRUE), 3))

show("group median", mae(round(median(g_fit$y)), g_hold$p0q0), "0.580")
show("simple regression (p2q0), rounded", mae(round(predict(m_simple, g_hold)), g_hold$p0q0), "0.594")
show("linear regression, six lags, rounded", mae(round(predict(m_linear, g_hold)), g_hold$p0q0), "0.593")
show("random forest, average, rounded", mae(round(predict(m_forest, g_hold)$predictions), g_hold$p0q0), "about 0.607")
show("random forest, median class", mae(median_class(m_class$model, g_hold, m_class$levels), g_hold$p0q0), "about 0.596")

# ---- 4. All big groups: median, average forest, median-class forest ----------
cat("\n== 4. All big groups (takes a few minutes) ==\n")
setkey(fit, group); setkey(hold, group)
res <- list()
for (g in big) {
  f <- fit[.(g), nomatch = NULL]; n <- hold[.(g), nomatch = NULL]
  if (nrow(n) == 0) next
  d  <- as.data.frame(f[, c("y", LAGS), with = FALSE])
  ma <- ranger(y ~ ., d, num.trees = 200, min.node.size = 20, seed = 1)
  mc <- fit_forest_class(f, LAGS)
  res[[g]] <- data.table(group = g, date = n$date, train = n$train, gare = n$gare,
                         arret = n$arret, p0q0 = n$p0q0,
                         p_median = round(median(f$y)),
                         p_forest_avg = round(predict(ma, n)$predictions),
                         p_forest_class = if (length(mc$levels) > 1) median_class(mc$model, n, mc$levels) else mc$levels[1])
}
bigres <- rbindlist(res)
tl <- bigres$arret %in% TEST_STOPS
show("big-group holdout rows", nrow(bigres), "109914")
show("group median, all / test-like",
     paste(mae(bigres$p_median, bigres$p0q0), mae(bigres$p_median[tl], bigres$p0q0[tl])), "0.637 0.678")
show("forest average, all / test-like",
     paste(mae(bigres$p_forest_avg, bigres$p0q0), mae(bigres$p_forest_avg[tl], bigres$p0q0[tl])), "0.624 0.664")
show("forest median class, all / test-like",
     paste(mae(bigres$p_forest_class, bigres$p0q0), mae(bigres$p_forest_class[tl], bigres$p0q0[tl])), "0.601 0.636")

# ---- 5. Global model for the small groups, and the whole holdout -------------
cat("\n== 5. Global model and whole holdout ==\n")
GLOBAL_FEATURES <- c(LAGS, "arret", "gmean", "smean")
g_model <- fit_forest_class(fit, GLOBAL_FEATURES, trees = 100, node = 50, sample.fraction = 0.2)
hold[, p_global := median_class(g_model$model, as.data.frame(hold[, GLOBAL_FEATURES, with = FALSE]), g_model$levels)]
hold <- merge(hold, bigres[, .(date, train, gare, p_forest_class)], by = c("date", "train", "gare"), all.x = TRUE)
hold[, isbig := !is.na(p_forest_class)]
hold[, p_final := ifelse(isbig, p_forest_class, p_global)]

small <- hold[isbig == FALSE]
show("small-group holdout rows", nrow(small), "20552")
show("small groups: median table", mae(small$pred_median, small$p0q0), "0.825")
show("small groups: global median-class forest", mae(small$p_global, small$p0q0), "about 0.80")
show("FINAL forest model, all holdout rows", mae(hold$p_final, hold$p0q0), "about 0.632")
show("FINAL forest model, test-like rows", mae(hold[testlike == TRUE]$p_final, hold[testlike == TRUE]$p0q0), "about 0.68")

# ---- 6. Refit on all training data and write the submission ------------------
cat("\n== 6. Submission ==\n")
test   <- fread(file.path(data_dir, f_xtest))
sample <- fread(file.path(data_dir, f_ysample))
for (cc in LAGS) set(test, j = cc, value = pmin(pmax(test[[cc]], -30), 15))
test[, group := paste(gare, arret, sep = "_")]
test[, row_order := .I]

all_train <- add_group_stats(train, train)
test      <- add_group_stats(train, test)
g_all     <- fit_forest_class(all_train, GLOBAL_FEATURES, trees = 100, node = 50, sample.fraction = 0.2)
test[, pred := median_class(g_all$model, as.data.frame(test[, GLOBAL_FEATURES, with = FALSE]), g_all$levels)]

big_all <- train[, .N, by = group][N >= 500, group]
setkey(train, group); n_group <- 0L
for (g in intersect(big_all, unique(test$group))) {
  f  <- train[.(g)]
  mc <- fit_forest_class(f, LAGS)
  if (length(mc$levels) < 2) next
  ix <- which(test$group == g)
  set(test, i = ix, j = "pred", value = median_class(mc$model, as.data.frame(test[ix, LAGS, with = FALSE]), mc$levels))
  n_group <- n_group + length(ix)
}
setorder(test, row_order)
show("test rows predicted by their own group model", n_group, "16110")
show("test rows predicted by the global model", nrow(test) - n_group, "4547")
out <- copy(sample); out[, p0q0 := as.integer(test$pred)]
fwrite(out, "submission_best_model_check.csv")
cat("written: submission_best_model_check.csv\n")

# ---- 7. Optional: gradient boosting with an MAE objective (needs lightgbm) ----
if (requireNamespace("lightgbm", quietly = TRUE)) {
  cat("\n== 7. Gradient boosting, MAE objective ==\n")
  library(lightgbm)
  stations <- sort(unique(train$gare))
  GB <- c(GLOBAL_FEATURES, "gare_id")
  to_matrix <- function(d) {
    d <- copy(d); d[, gare_id := match(gare, stations) - 1L]
    m <- as.matrix(d[, GB, with = FALSE]); storage.mode(m) <- "double"; m
  }
  params <- list(objective = "regression_l1", learning_rate = 0.05, num_leaves = 63,
                 min_data_in_leaf = 100, feature_fraction = 0.8, bagging_fraction = 0.8,
                 bagging_freq = 1, verbose = -1, seed = 1)
  gb <- lgb.train(params, lgb.Dataset(to_matrix(fit), label = fit$y, categorical_feature = "gare_id"),
                  nrounds = 1500, verbose = -1)
  hold[, p_gb := round(predict(gb, to_matrix(hold)))]
  show("gradient boosting, all holdout rows", mae(hold$p_gb, hold$p0q0), "about 0.636")
  show("gradient boosting, test-like rows", mae(hold[testlike == TRUE]$p_gb, hold[testlike == TRUE]$p0q0), "about 0.687")
} else {
  cat("\n(step 7 skipped: package lightgbm is not installed)\n")
}
cat("\nDone.\n")
