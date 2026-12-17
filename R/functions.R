# Helpers shared by analysis_main.Rmd and analysis_supplementary.Rmd

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(haven)
  library(readxl)
  library(lme4)
  library(lmerTest)
  library(emmeans)
  library(performance)
  library(ggplot2)
})
options(width = 200, dplyr.summarise.inform = FALSE)

OUTPUTS <- "results/model_outputs"                            # params.csv / trials.csv per model (MATLAB, collect_model_outputs.m)
MODELS  <- c(M1 = "IP2_no_learning", M2 = "IP2_etaA", M3 = "IP2_pS_no_learning", M4 = "IP2_pS_etaA", M5 = "IP2_pS_etaA_etaD",
             M6 = "IP1_IP2_no_learning", M7 = "IP1_IP2", M8 = "IP1_IP2_pS_no_learning", M9 = "IP1_IP2_pS",
             M10 = "IP1_IP2_pS_etaD", M11 = "IP1_IP2_pS_etaLower", M12 = "IP1_IP2_pS_IP1Change")
rect <- function(x) 0.5 + abs(x - 0.5)                        # rectify around .5 (Smith et al., 2020)
cen  <- function(x) as.numeric(x - mean(x, na.rm = TRUE))     # mean-centre

# ---- data

# Load questionnaire data; change scores = follow-up minus baseline
load_questionnaires <- function(file = "data/data_AD.sav") {
  read_sav(file) %>% filter(!is.na(Compliance)) %>% zap_labels() %>%
    rename(Participant = ID2, Sex = GenderBirth) %>%
    mutate(Participant = trimws(as.character(Participant)), Group = Intervention,
           dT = F_STAI_T - BL_STAI_T, dS = F_STAI_S - BL_STAI_S,
           dDIF = F_TAS_DIF - BL_TAS_DIF, dDDF = F_TAS_DDF - BL_TAS_DDF, dEOT = F_TAS_EOT - BL_TAS_EOT, dTAS = F_TAS_total - BL_TAS_total,
           dPHQ = F_PHQ9 - BL_PHQ9, dPANASn = F_PANAS_negative - BL_PANAS_negative,
           dd = F_d_prime - BL_d_prime, ddabs = abs(F_d_prime) - abs(BL_d_prime), dC = F_C - BL_C, dHCT = F_Track_meanacc - BL_Track_meanacc)
}

load_params <- function(model, dir = OUTPUTS) {               # posterior means of one model; precisions rectified
  p <- read_csv(file.path(dir, model, "params.csv"), show_col_types = FALSE)
  p$IP1  <- rect(p$IP1_prec)
  p$IP2r <- rect(p$IP2_prec)
  p$dIP2 <- rect(p$IP2_end) - rect(p$IP2_prec)
  if (!"pS" %in% names(p)) p$pS <- NA_real_
  p
}

load_confidence <- function(file = "data/AD_training_trial_by_trial.xlsx") {
  # Sheets = sessions (skip the first); 40 trials per sheet, 20 rest + 20 exercise.
  # trial = 1-240, matching trials.csv
  sh <- excel_sheets(file)[-1]
  vas <- lapply(seq_along(sh), function(i) {
    d <- suppressMessages(read_excel(file, sheet = sh[i]))[1:40, ]
    names(d)[1] <- "TrialInSession"
    d <- d[, !names(d) %in% "Subject"]
    d <- d[, !grepl("^\\.\\.\\.", names(d))]
    d$TrialInSession <- 1:40
    d %>% mutate(across(everything(), ~ suppressWarnings(as.numeric(.)))) %>%
      pivot_longer(-TrialInSession, names_to = "Participant", values_to = "confidence") %>%
      mutate(trial = (i - 1) * 40 + TrialInSession)
  }) %>% bind_rows()
  vas$confidence[vas$confidence %in% c(-999, -111)] <- NA     # missing-value codes
  vas
}

vars_AD <- c("Participant", "Group", "Age", "Sex", "BL_STAI_T", "BL_STAI_S", "BL_AQ", "BL_TAS_DIF", "BL_d_prime",
             "dT", "dS", "dDIF", "dDDF", "dEOT", "dTAS", "dPHQ", "dPANASn", "dd", "ddabs", "dC", "dHCT")

prep <- function(p, hr, df_AD) {                              # merge, sum-code sex, mean-centre
  m <- p %>% inner_join(hr, by = "Participant") %>% inner_join(df_AD[, vars_AD], by = "Participant")
  m$Sex <- ifelse(m$Sex == 0, -1, 1)
  m$IP1raw <- m$IP1
  for (v in c("Age", "BL_STAI_T", "BL_STAI_S", "IP1", "pS", "dIP2", "HR", "HRSD")) {
    if (any(!is.na(m[[v]]))) m[[v]] <- cen(m[[v]])
  }
  for (v in c("dDIF", "dDDF", "dEOT", "dTAS", "dPHQ", "dPANASn", "dd", "ddabs", "dC", "dHCT")) {
    m[[paste0(v, "c")]] <- cen(m[[v]])
  }
  m$blDIF <- cen(m$BL_TAS_DIF)
  m$AQc   <- cen(m$BL_AQ)
  m
}

# ---- model summaries

report <- function(m, name = deparse(substitute(m))) {        # coefficients, fit, residual normality
  s  <- summary(m)
  sw <- shapiro.test(residuals(m))
  cat(name, "| n =", nobs(m), "| df =", m$df.residual, "| R2 =", round(s$r.squared, 3), "/ adj", round(s$adj.r.squared, 3),
      "| Shapiro W =", round(sw$statistic, 3), "p =", signif(sw$p.value, 3), "\n")
  co <- cbind(round(s$coefficients, 4), round(confint(m), 3))
  print(co)
  invisible(m)
}

nested <- function(m0, m1) {                                  # F test for nested models, with R2, AIC and BIC
  a <- anova(m0, m1)
  data.frame(F = a$F[2], df1 = a$Df[2], df2 = a$Res.Df[2], p = a$`Pr(>F)`[2], R2_0 = summary(m0)$r.squared, R2_1 = summary(m1)$r.squared,
             dR2 = summary(m1)$r.squared - summary(m0)$r.squared, AIC0 = AIC(m0), AIC1 = AIC(m1), BIC0 = BIC(m0), BIC1 = BIC(m1), n = nobs(m1))
}

partial_f2 <- function(full, term) {                          # Cohen's f2 for one term
  red <- update(full, as.formula(paste(". ~ . -", term)), data = model.frame(full))
  (summary(full)$r.squared - summary(red)$r.squared) / (1 - summary(full)$r.squared)
}

loo_r2 <- function(f, d, y) {                                 # leave-one-out R2 (negative: worse than the sample mean)
  pr <- sapply(seq_len(nrow(d)), function(i) predict(lm(f, d[-i, ]), d[i, , drop = FALSE]))
  1 - sum((d[[y]] - pr)^2) / sum((d[[y]] - mean(d[[y]]))^2)
}

simple_slopes <- function(f, d, x, mod, sd_mod) {             # slope of x at the mean and +/- 1 SD of the (centred) moderator, FDR-corrected
  res <- lapply(c(-1, 0, 1), function(k) {
    z <- d
    z[[mod]] <- z[[mod]] - k * sd_mod
    s <- summary(lm(f, z))$coefficients[x, ]
    data.frame(at = c("-1 SD", "mean", "+1 SD")[k + 2], B = s[1], SE = s[2], t = s[3], p = s[4])
  }) %>% bind_rows()
  res$p_fdr <- p.adjust(res$p, "fdr")
  rownames(res) <- NULL
  res
}

kr <- function(m) {                                           # mixed-model coefficients with Kenward-Roger df
  x <- as.data.frame(coef(summary(m, ddf = "Kenward-Roger")))
  names(x) <- c("B", "SE", "df", "t", "p")
  x
}

# ---- model assumptions

print_sw_normality <- function(model) {
  # Shapiro-Wilk test of model residuals (up to 5000 observations)
  shapiro_test <- shapiro.test(residuals(model))
  cat("Shapiro-Wilk: W =", round(shapiro_test$statistic, 3), "p =", signif(shapiro_test$p.value, 3), "\n")
}

print_vif_snippet <- function(model, digits = 2) {
  # Run collinearity check
  vif_df <- as.data.frame(check_collinearity(model))

  # Create "term: VIF" pairs
  vif_values <- sprintf(paste0("%.", digits, "f"), vif_df$VIF)
  cat("VIF:", paste0(vif_df$Term, ": ", vif_values, collapse = "; "), "\n")
}

check_model_assumptions <- function(model, name = deparse(substitute(model))) {
  cat("\n", name, "\n", sep = "")

  # Shapiro-Wilk gives an error above 5000 observations: print it and carry on
  tryCatch(print_sw_normality(model),
           error = function(e) cat("Shapiro-Wilk not run:", conditionMessage(e), "\n"))

  print_vif_snippet(model)

  resid_cond  <- residuals(model)
  fitted_cond <- fitted(model)

  # Side by side: homoscedasticity, QQ plot and histogram of residuals
  old_par <- par(mfrow = c(1, 3), oma = c(0, 0, 2, 0))
  on.exit(par(old_par))

  plot(fitted_cond, resid_cond,
       xlab = "Fitted values", ylab = "Conditional residuals")
  abline(h = 0, lty = 2)

  qqnorm(resid_cond, main = "QQ Plot of Residuals")
  qqline(resid_cond, col = "red", lty = 2)

  hist(resid_cond, breaks = 20, main = "Histogram of Residuals",
       xlab = "Residuals", ylab = "Frequency", col = "white")

  mtext(name, outer = TRUE)
}
