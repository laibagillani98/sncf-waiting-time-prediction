# =============================================================================
# Idea 2: give each row the lags of the SAME train's other rows
# Part A builds the wide table and saves it as CSV files you can open and show.
# Part B (optional, needs lightgbm) checks on the holdout that it helps.
# Needs: data.table.  Optional: lightgbm.
# Running time: Part A a few seconds, Part B about 2 to 4 minutes.
# =============================================================================

library(data.table)

data_dir <- "data"                          # folder that holds the CSV files
f_xtrain <- "x_train_final.csv"
f_ytrain <- "y_train_final_j5KGWWK.csv"
f_xtest  <- "x_test_final.csv"

LAGS <- c("p2q0", "p3q0", "p4q0", "p0q2", "p0q3", "p0q4")
TEST_STOPS <- c(12, 18, 24, 30, 36)

# ---- The one function that does idea 2 ---------------------------------------
# For every row it looks up the same train (same date, same train id) at
# 6 and 12 stops earlier and later, and copies that row's six lags in as new
# columns.  If the train has no such row, the new columns stay empty (NA).
add_other_rows <- function(d) {
  d <- copy(d)
  d[, row_id := .I]
  offsets <- c(before12 = -12, before6 = -6, after6 = 6, after12 = 12)
  for (nm in names(offsets)) {
    other <- d[, c("date", "train", "arret", LAGS), with = FALSE]
    other[, arret := arret - offsets[[nm]]]            # so that it lines up with the current row
    setnames(other, LAGS, paste0(nm, "_", LAGS))
    other <- unique(other, by = c("date", "train", "arret"))
    d <- merge(d, other, by = c("date", "train", "arret"), all.x = TRUE, sort = FALSE)
  }
  d[, has_before6 := !is.na(before6_p2q0)]
  d[, has_after6  := !is.na(after6_p2q0)]
  setorder(d, row_id)
  d[, row_id := NULL]
  d
}

# ---- Part A: build the wide table for the test file --------------------------
cat("\n== Part A: the wide table ==\n")
test <- fread(file.path(data_dir, f_xtest))
test[, date := as.IDate(date)]
wide_test <- add_other_rows(test)

cat("test rows:", nrow(wide_test), "(expected 20657)\n")
cat("columns before:", ncol(test), "| columns after:", ncol(wide_test), "\n")
cat("share of test rows with a row 6 stops later: ", round(mean(wide_test$has_after6), 3), "(expected 0.596)\n")
cat("share of test rows with a row 6 stops earlier:", round(mean(wide_test$has_before6), 3), "(expected 0.596)\n")

fwrite(wide_test, "idea2_test_wide.csv")
cat("written: idea2_test_wide.csv\n")

# One train as an example, to show people how a row is formed
ex_key <- wide_test[, .N, by = .(date, train)][N == 3][1]
ex <- wide_test[date == ex_key$date & train == ex_key$train][order(arret)]
example <- ex[, .(train, date, gare, arret,
                  own_stops     = paste(arret - 4, arret - 3, arret - 2, sep = ", "),
                  own_values    = paste(p4q0, p3q0, p2q0, sep = ", "),
                  later_row     = ifelse(has_after6, paste("stop", arret + 6), "none"),
                  later_stops   = ifelse(has_after6, paste(arret + 2, arret + 3, arret + 4, sep = ", "), ""),
                  later_values  = ifelse(has_after6, paste(after6_p4q0, after6_p3q0, after6_p2q0, sep = ", "), ""))]
cat("\nExample: one train with three rows in the test file\n")
print(example)
fwrite(example, "idea2_example_train.csv")
cat("written: idea2_example_train.csv\n")

# ---- Part B (optional): does it help?  Holdout check with gradient boosting --
if (requireNamespace("lightgbm", quietly = TRUE)) {
  cat("\n== Part B: holdout check (a few minutes) ==\n")
  library(lightgbm)
  x <- fread(file.path(data_dir, f_xtrain))
  y <- fread(file.path(data_dir, f_ytrain))
  train <- x[, c("train", "gare", "date", "arret", LAGS), with = FALSE]
  train[, date := as.IDate(date)]
  train[, p0q0 := y$p0q0]
  train <- unique(train, by = c("date", "train", "gare"))
  for (cc in LAGS) set(train, j = cc, value = pmin(pmax(train[[cc]], -30), 15))   # clip lags
  train[, y := pmin(pmax(p0q0, -10), 10)]
  train <- add_other_rows(train)                         # the same function as for the test file
  train[, group := paste(gare, arret, sep = "_")]
  stations <- sort(unique(train$gare))
  train[, gare_id := match(gare, stations) - 1L]

  days   <- sort(unique(train$date))
  cutoff <- days[length(days) - 17]                      # last 18 days = holdout
  fit    <- train[date <  cutoff]
  hold   <- train[date >= cutoff]

  # usual value of the group and of the station, from the fit rows only
  gs <- fit[, .(gN = .N, gmean = mean(y)), by = group]
  ss <- fit[, .(smean = mean(y)), by = gare]
  add_usual <- function(d) {
    d <- merge(d, gs, by = "group", all.x = TRUE, sort = FALSE)
    d <- merge(d, ss, by = "gare",  all.x = TRUE, sort = FALSE)
    d[is.na(smean), smean := mean(fit$y)]
    d[is.na(gN) | gN < 30, gmean := smean]
    d
  }
  fit <- add_usual(fit); hold <- add_usual(hold)

  BASE    <- c(LAGS, "arret", "gare_id", "gmean", "smean")
  EARLIER <- c(paste0("before6_", LAGS), paste0("before12_", LAGS))
  LATER   <- c(paste0("after6_", LAGS),  paste0("after12_", LAGS))
  to_matrix <- function(d, cols) { m <- as.matrix(d[, cols, with = FALSE]); storage.mode(m) <- "double"; m }
  params <- list(objective = "regression_l1", learning_rate = 0.1, num_leaves = 63,
                 min_data_in_leaf = 100, feature_fraction = 0.8, bagging_fraction = 0.8,
                 bagging_freq = 1, verbose = -1, seed = 1)
  testlike <- hold$arret %in% TEST_STOPS
  check <- function(label, cols, expected) {
    m <- lgb.train(params, lgb.Dataset(to_matrix(fit, cols), label = fit$y, categorical_feature = "gare_id"),
                   nrounds = 800, verbose = -1)
    p <- round(predict(m, to_matrix(hold, cols)))
    cat(sprintf("%-38s test-like rows: %.3f   (expected about %s)\n", label,
                mean(abs(p[testlike] - hold$p0q0[testlike])), expected))
  }
  check("row on its own",                 BASE,                      "0.687")
  check("+ the train's earlier rows",     c(BASE, EARLIER),          "0.678")
  check("+ the train's later rows",       c(BASE, EARLIER, LATER),   "0.647")
} else {
  cat("\n(Part B skipped: package lightgbm is not installed)\n")
}
cat("\nDone.\n")
