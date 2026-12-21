#!/usr/bin/env Rscript
# sex_stratified_de.R - disease-vs-normal DE within each sex for one finished cohort folder of the
# omic workflow (omic_<cell type>/), for the female-vs-male 4-quadrant figure
# (plot_sex_stratified_scatter.py).
#
# Reuses the cohort the workflow sampled: the two foranalysis matrices (linear CP10K), each
# metacell's source dataset (de_covariates_*.csv) and its sex and donor (labels.csv). Scale and
# genes match run_casestudy.R (log2(CP10K + 1); genes finite in >= 80% of metacells with nonzero
# variance, filtered on the whole cohort). Metacells without a female/male label are then dropped
# and one limma model is fitted to the four groups:
#   ~ 0 + group + dataset,  group = status x sex,  donor as random block (duplicateCorrelation)
# with robust trended eBayes. There is no chrY score: sex is in the group term. Contrasts: the
# disease effect in each sex (the figure's two axes), the sex effect within each status, and
#   interaction = (disease effect in males) - (disease effect in females),
# the formal test of a sex-dependent disease response.
#
# Usage: Rscript sex_stratified_de.R <cohort_dir> <out_dir> [abs_log2FC] [cores] [min_detection]
# min_detection (default 0: no filter) is a fraction: a gene enters the model only if it has a count
# in at least that share of the model's metacells. summary.json then records it as detection_filter.
# Writes merged_de.csv (the plot script's input), sex_disease_interaction.csv (all contrasts)
# and summary.json. abs_log2FC (default 0.5) is the figure's |log2FC| cutoff; it only sets the
# category counts in summary.json, so pass the value given to the plot script's --lfc-threshold.
# cores (default: the CPUs this job may use, from `nproc`) runs duplicateCorrelation, almost all of
# the run time, on that many forked workers; the result equals the serial call's (see
# duplicate_correlation_parallel). Start R with MKL_NUM_THREADS=1 when cores > 1, so the workers'
# BLAS does not start threads of its own (run_ad_sex_stratified.py does).

suppressPackageStartupMessages({ library(data.table); library(limma) })

LFC_THR <- 0.5   # 4-quadrant figure cutoffs (default; see Usage)
FDR_THR <- 0.05
GROUPS <- c("normal.female", "normal.male", "disease.female", "disease.male")

find_one <- function(dir, pattern) {
  f <- list.files(dir, pattern, full.names = TRUE)
  if (length(f) != 1L) stop(sprintf("Expected one file matching %s in %s, found %d.", pattern, dir, length(f)))
  f
}

read_expr <- function(path) {
  dt <- fread(path)
  genes <- as.character(dt[[1]])
  dt[, 1 := NULL]
  mat <- as.matrix(dt)
  rownames(mat) <- genes
  storage.mode(mat) <- "numeric"
  mat
}

read_cohort <- function(cohort_dir) {
  ref <- read_expr(find_one(cohort_dir, "^foranalysis_combined_normal_df_.*\\.csv$"))
  alt <- read_expr(find_one(cohort_dir, "^foranalysis_combined_disease_df_.*\\.csv$"))
  cov <- fread(find_one(cohort_dir, "^de_covariates_.*\\.csv$"), colClasses = "character")
  lab <- fread(file.path(cohort_dir, "labels.csv"), colClasses = "character")

  genes <- intersect(rownames(ref), rownames(alt))
  expr <- log2(cbind(ref[genes, ], alt[genes, ]) + 1)
  expr <- expr[rowSums(is.finite(expr)) >= ncol(expr) * 0.8, , drop = FALSE]
  v <- apply(expr, 1, stats::var, na.rm = TRUE)
  expr <- expr[is.finite(v) & v > 0, , drop = FALSE]

  # labels.csv rows are [disease block; normal block], each in ds_/ns_sample_<i> order. Check the
  # join on status and dataset instead of trusting the order.
  if (nrow(lab) != ncol(expr)) stop(sprintf("labels.csv has %d rows for %d metacells.", nrow(lab), ncol(expr)))
  is_alt <- startsWith(colnames(expr), "ds_sample_")
  row <- ifelse(is_alt, 0L, ncol(alt)) + as.integer(sub("^[dn]s_sample_", "", colnames(expr))) + 1L
  if (anyNA(row) || anyDuplicated(row) || any(row > nrow(lab))) stop("Unexpected matrix column names.")
  lab <- lab[row]
  lab_normal <- tolower(trimws(lab$disease_BMG_name)) == "normal"   # raw `disease` keeps source spellings
  if (any(lab_normal == is_alt)) stop("labels.csv disease status does not match the matrix columns.")
  dataset <- cov$dataset_id[match(colnames(expr), cov$sample)]
  if (anyNA(dataset) || any(dataset != lab$dataset_id)) stop("labels.csv datasets do not match de_covariates.")

  meta <- data.frame(sample = colnames(expr), status = ifelse(is_alt, "disease", "normal"),
                     sex = tolower(trimws(lab$sex_normalized)), dataset = dataset,
                     donor = paste(lab$source, lab$dataset_id, lab$donor_id, sep = "|"),
                     stringsAsFactors = FALSE)
  list(expr = expr, meta = meta)
}

job_cores <- function() {
  # CPUs this process may use: nproc reads the affinity mask a Slurm job sets, where detectCores()
  # would count the whole machine. GNU nproc also obeys OMP_NUM_THREADS / OMP_THREAD_LIMIT, which
  # cap BLAS threads, not this job's CPUs, so they are unset for the call.
  n <- suppressWarnings(as.integer(tryCatch(
    system2("env", c("-u", "OMP_NUM_THREADS", "-u", "OMP_THREAD_LIMIT", "nproc"), stdout = TRUE),
    error = function(e) NA)))
  if (length(n) != 1L || is.na(n) || n < 1L) 1L else n
}

# limma::duplicateCorrelation over chunks of genes on `cores` forked workers. Each gene's mixed-model
# fit is independent, and limma clamps each gene's correlation with limits that depend only on the
# samples (the largest block), so the per-gene values equal one serial call's. The consensus is
# limma's own last step, tanh(trimmed mean of atanh(rho)), over all genes.
duplicate_correlation_parallel <- function(expr, design, block, cores, trim = 0.15) {
  if (cores <= 1L || nrow(expr) < 2L * cores) {
    return(duplicateCorrelation(expr, design, block = block, trim = trim))
  }
  rows <- seq_len(nrow(expr))
  chunks <- split(rows, cut(rows, breaks = cores * 4L, labels = FALSE))
  parts <- parallel::mclapply(chunks, function(i) {
    duplicateCorrelation(expr[i, , drop = FALSE], design, block = block, trim = trim)$atanh.correlations
  }, mc.cores = cores, mc.preschedule = FALSE)
  failed <- vapply(parts, function(p) inherits(p, "try-error") || is.null(p), logical(1))
  if (any(failed)) stop("duplicateCorrelation failed in ", sum(failed), " of ", length(parts), " gene chunks.")
  arho <- unlist(parts, use.names = FALSE)
  if (length(arho) != nrow(expr)) stop("Gene chunks returned ", length(arho), " correlations for ", nrow(expr), " genes.")
  mrho <- tanh(mean(arho, trim = trim, na.rm = TRUE))
  list(consensus.correlation = mrho, cor = mrho, atanh.correlations = arho)
}

fit_joint_model <- function(expr, meta, cores = 1L) {
  group <- factor(paste(meta$status, meta$sex, sep = "."), levels = GROUPS)
  dataset <- droplevels(factor(meta$dataset))
  formula <- "~ 0 + group + dataset"
  design <- model.matrix(~ 0 + group + dataset)
  if (nlevels(dataset) < 2L || qr(design)$rank < ncol(design)) {
    message("Dataset term omitted: single dataset or confounded with group.")
    formula <- "~ 0 + group"
    design <- model.matrix(~ 0 + group)
  }
  colnames(design)[seq_along(GROUPS)] <- GROUPS
  colnames(design) <- make.names(colnames(design), unique = TRUE)
  started <- Sys.time()
  corfit <- duplicate_correlation_parallel(expr, design, meta$donor, cores)
  rho <- corfit$consensus.correlation
  if (!is.finite(rho)) stop("duplicateCorrelation returned a non-finite consensus.")
  message(sprintf("duplicateCorrelation: %d genes on %d cores, %.1f min", nrow(expr), cores,
                  as.numeric(difftime(Sys.time(), started, units = "mins"))))
  message(sprintf("DE model: %s, donor block, consensus within-donor correlation = %.3f", formula, rho))
  fit <- lmFit(expr, design, block = meta$donor, correlation = rho)
  cm <- makeContrasts(
    disease_in_female = disease.female - normal.female,
    disease_in_male = disease.male - normal.male,
    sex_in_disease = disease.male - disease.female,
    sex_in_normal = normal.male - normal.female,
    interaction = (disease.male - normal.male) - (disease.female - normal.female),
    levels = design)
  fit2 <- eBayes(contrasts.fit(fit, cm), robust = TRUE, trend = TRUE)
  tables <- lapply(colnames(cm), function(k) {
    t <- topTable(fit2, coef = k, number = Inf, sort.by = "none")
    setNames(t[, c("logFC", "P.Value", "adj.P.Val")], paste(k, c("logFC", "P", "FDR"), sep = "_"))
  })
  list(table = data.frame(Gene = rownames(expr), do.call(cbind, tables), check.names = FALSE),
       formula = formula, rho = rho)
}

main <- function(args) {
  if (!length(args) %in% 2:5) {
    stop("Usage: Rscript sex_stratified_de.R <cohort_dir> <out_dir> [abs_log2FC] [cores] [min_detection]")
  }
  if (length(args) >= 3L) {
    LFC_THR <- suppressWarnings(as.numeric(args[3]))
    if (!is.finite(LFC_THR) || LFC_THR <= 0) stop("abs_log2FC must be a positive number.")
  }
  cores <- if (length(args) >= 4L) suppressWarnings(as.integer(args[4])) else job_cores()
  if (is.na(cores) || cores < 1L) stop("cores must be a positive integer.")
  min_detection <- if (length(args) == 5L) suppressWarnings(as.numeric(args[5])) else 0
  if (!is.finite(min_detection) || min_detection < 0 || min_detection >= 1) {
    stop("min_detection must be a fraction from 0 (no filter) to below 1.")
  }
  dir.create(args[2], showWarnings = FALSE, recursive = TRUE)
  cohort <- read_cohort(args[1])
  keep <- cohort$meta$sex %in% c("female", "male")
  expr <- cohort$expr[, keep, drop = FALSE]
  meta <- cohort$meta[keep, ]
  message(sprintf("%d genes; %d of %d metacells with a female/male label", nrow(expr), sum(keep), length(keep)))
  # Optional detection filter: a gene enters the model only if it has a count in at least
  # min_detection of the model's metacells (all four groups together). Off by default.
  genes_before_filter <- nrow(expr)
  if (min_detection > 0) {
    expr <- expr[rowMeans(expr > 0, na.rm = TRUE) >= min_detection, , drop = FALSE]
    message(sprintf("detection filter: %d of %d genes have a count in at least %g%% of the metacells",
                    nrow(expr), genes_before_filter, 100 * min_detection))
  }
  key <- factor(paste(meta$status, meta$sex, sep = "."), levels = GROUPS)
  groups <- data.frame(group = GROUPS, metacells = as.integer(table(key)),
                       donors = as.integer(tapply(meta$donor, key, function(d) length(unique(d)))))
  print(groups, row.names = FALSE)
  if (any(groups$metacells < 2L)) stop("Each status x sex group needs at least two metacells.")

  model <- fit_joint_model(expr, meta, cores)
  out <- model$table
  fwrite(out[order(out$interaction_P), ], file.path(args[2], "sex_disease_interaction.csv"))
  merged <- data.frame(gene = out$Gene,
                       log2FC_female = out$disease_in_female_logFC, pvalue_female = out$disease_in_female_P,
                       FDR_female = out$disease_in_female_FDR,
                       log2FC_male = out$disease_in_male_logFC, pvalue_male = out$disease_in_male_P,
                       FDR_male = out$disease_in_male_FDR,
                       interaction_logFC = out$interaction_logFC, interaction_P = out$interaction_P,
                       interaction_FDR = out$interaction_FDR)
  fwrite(merged, file.path(args[2], "merged_de.csv"))

  # The figure's categories, and how many one-sex genes the interaction test supports
  f_sig <- merged$FDR_female < FDR_THR & abs(merged$log2FC_female) >= LFC_THR
  m_sig <- merged$FDR_male < FDR_THR & abs(merged$log2FC_male) >= LFC_THR
  one_sex <- xor(f_sig, m_sig)
  same <- sign(merged$log2FC_female) == sign(merged$log2FC_male)
  int_sig <- merged$interaction_FDR < FDR_THR
  summary <- list(
    cohort_dir = normalizePath(args[1]), model = model$formula, donor_block = "source|dataset_id|donor_id",
    within_donor_correlation = model$rho, genes = nrow(expr),
    metacells_dropped_unknown_sex = sum(!keep), groups = groups,
    cutoffs = list(abs_log2FC = LFC_THR, FDR = FDR_THR),
    pearson_r_female_male = cor(merged$log2FC_female, merged$log2FC_male),
    both_same_direction = sum(f_sig & m_sig & same), discordant = sum(f_sig & m_sig & !same),
    one_sex_only = sum(one_sex), one_sex_same_sign_in_other_sex = sum(one_sex & same),
    one_sex_interaction_FDR_below_cutoff = sum(one_sex & int_sig),
    interaction_FDR_below_cutoff = sum(int_sig),
    top_interaction_genes = head(merged[order(merged$interaction_P), c("gene", "log2FC_female", "log2FC_male",
                                                                     "interaction_logFC", "interaction_FDR")], 15))
  if (min_detection > 0) {
    summary$detection_filter <- list(min_fraction = min_detection, genes_before = genes_before_filter)
  }
  jsonlite::write_json(summary, file.path(args[2], "summary.json"), auto_unbox = TRUE, pretty = TRUE, digits = 4)
  message(sprintf(paste0("r(female, male) = %.2f; both same direction %d, discordant %d, one sex only %d ",
                         "(%d with interaction FDR < %.2f); interaction FDR < %.2f: %d genes"),
                  summary$pearson_r_female_male, summary$both_same_direction, summary$discordant,
                  summary$one_sex_only, summary$one_sex_interaction_FDR_below_cutoff, FDR_THR, FDR_THR,
                  summary$interaction_FDR_below_cutoff))
}

if (sys.nframe() == 0L) main(commandArgs(trailingOnly = TRUE))
