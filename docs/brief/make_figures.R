# Brief figures in R (ggplot2). Run from the repo root:
#   python docs/brief/export_figure_data.py   # writes docs/brief/data/*.csv from the package
#   python -m analytics_copilot.bench analyze  # writes docs/brief/data/bird_*.csv from the runs
#   Rscript docs/brief/make_figures.R

suppressPackageStartupMessages(library(ggplot2))

args <- commandArgs(trailingOnly = FALSE)
HERE <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(HERE, "theme_brief.R"))
FIG  <- file.path(HERE, "figures")
DATA <- file.path(HERE, "data")
dir.create(FIG, showWarnings = FALSE)
rd <- function(f) read.csv(file.path(DATA, f), stringsAsFactors = FALSE, check.names = FALSE)

# ---- 1. Architecture --------------------------------------------------------
architecture <- function() {
  fills <- c(main = "#e8edf5", plain = "#ffffff", grey = "#f4f4f4", strong = BRIEF_PAL[["navy"]],
             warn = "#f6e6e1")
  lines <- c(main = BRIEF_PAL[["navy"]], plain = BRIEF_PAL[["navy"]], grey = "#8a8a8a",
             strong = BRIEF_PAL[["navy"]], warn = BRIEF_PAL[["brick"]])
  inks  <- c(main = BRIEF_INK, plain = BRIEF_INK, grey = BRIEF_INK, strong = "#ffffff",
             warn = BRIEF_PAL[["brick"]])
  n <- data.frame(
    x = c(0.85, 3.05, 5.55, 8.20, 10.80, 10.80, 10.80, 7.05, 7.05, 2.10, 8.20),
    y = c(4.70, 4.70, 4.70, 4.70, 4.70, 2.80, 0.90, 1.60, 0.50, 0.90, 2.85),
    w = c(1.50, 2.00, 2.10, 2.30, 2.00, 2.00, 2.00, 2.90, 2.90, 3.60, 2.00),
    h = c(1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 0.80, 0.80, 1.00, 0.80),
    label = c("Business\nquestion", "Schema RAG\n(keyword retriever)",
              "LLM: text-to-SQL\n(structured output,\nconfidence)",
              "SQL validator\nparse | SELECT-only |\nallow-list | LIMIT 1000",
              "Executor\nruns validated SQL", "Backend protocol\nDuckDB | Databricks",
              "Result rows", "LLM: summarizer\n(question + SQL + rows)",
              "viz.py (optional)\nchart from result shape",
              "AnswerResult:\nSQL + table + chart + summary", "Rejected: error,\nnothing executed"),
    kind = c("plain", "main", "main", "strong", "main", "grey", "main", "main", "main", "plain", "warn"),
    bold = c(FALSE, FALSE, FALSE, TRUE, FALSE, FALSE, FALSE, FALSE, FALSE, TRUE, FALSE)
  )
  e <- data.frame(
    x    = c(1.60, 4.05, 6.60, 9.35, 10.80, 10.80, 9.80, 9.80, 5.60, 5.60),
    y    = c(4.70, 4.70, 4.70, 4.70, 4.20, 2.30, 1.10, 0.70, 1.60, 0.50),
    xend = c(2.05, 4.50, 7.05, 9.80, 10.80, 10.80, 8.50, 8.50, 3.90, 3.90),
    yend = c(4.70, 4.70, 4.70, 4.70, 3.30, 1.40, 1.55, 0.55, 1.10, 0.70)
  )
  rej <- data.frame(x = 8.20, y = 4.20, xend = 8.20, yend = 3.25)
  arw <- arrow(length = unit(0.12, "cm"), type = "closed")
  p <- ggplot() +
    coord_equal(xlim = c(0, 12), ylim = c(0, 5.3), expand = FALSE, clip = "off") +
    theme_void(base_family = BRIEF_FONT) + theme(plot.margin = margin(2, 2, 2, 2)) +
    geom_segment(data = e, aes(x = x, y = y, xend = xend, yend = yend),
                 colour = "#555555", linewidth = 0.45, arrow = arw) +
    geom_segment(data = rej, aes(x = x, y = y, xend = xend, yend = yend),
                 colour = BRIEF_PAL[["brick"]], linewidth = 0.45, linetype = "22", arrow = arw) +
    geom_rect(data = n, aes(xmin = x - w / 2, xmax = x + w / 2, ymin = y - h / 2, ymax = y + h / 2),
              fill = fills[n$kind], colour = lines[n$kind], linewidth = 0.5) +
    geom_text(data = n, aes(x = x, y = y, label = label), family = BRIEF_FONT,
              colour = inks[n$kind], fontface = ifelse(n$bold, "bold", "plain"),
              size = 2.65, lineheight = 0.95) +
    annotate("text", x = 3.6, y = 2.85, family = BRIEF_FONT, fontface = "italic", size = 2.9,
             colour = BRIEF_INK, lineheight = 1.0,
             label = "The LLM never touches the database.\nThe validator is the trusted boundary.")
  save_brief(p, file.path(FIG, "architecture.png"), width = 6.5, height = 2.87)
}

# ---- 2. Query bank composition -----------------------------------------------
bank_composition <- function() {
  d <- rd("bank_composition.csv")
  d <- d[order(-d$questions, d$category), ]
  d$category <- factor(d$category, levels = rev(d$category))
  p <- ggplot(d, aes(questions, category)) +
    geom_col(width = 0.62, fill = BRIEF_HILITE) +
    geom_text(aes(label = questions), hjust = -0.35, family = BRIEF_FONT, size = 2.9) +
    scale_x_continuous(limits = c(0, max(d$questions) * 1.12), expand = c(0, 0),
                       breaks = scales::breaks_pretty(4)) +
    labs(x = "Questions", y = NULL) +
    theme_brief(base_size = 9, grid = "x") +
    theme(axis.line.x = element_blank())
  save_brief(p, file.path(FIG, "bank_composition.png"), width = 3.6, height = 1.9)
}

# ---- 3. Charts from gold-query results (chart type as chosen by viz.choose_chart) --
viz_line <- function() {
  d <- rd("viz_line.csv")
  stopifnot(all(d$chart_kind == "line"))
  d$x <- as.Date(substr(d$x, 1, 10))
  p <- ggplot(d, aes(x, y)) +
    geom_line(colour = BRIEF_HILITE, linewidth = 0.6) +
    geom_point(colour = BRIEF_HILITE, size = 1.3) +
    scale_x_date(breaks = seq(min(d$x), max(d$x), by = "2 months"), date_labels = "%b") +
    scale_y_continuous(labels = scales::label_dollar(scale = 1e-3, suffix = "K"),
                       limits = c(0, NA), expand = expansion(mult = c(0, 0.06))) +
    labs(x = paste(d$x_name[1], "(2025)"), y = d$y_name[1]) +
    theme_brief(base_size = 8.5)
  save_brief(p, file.path(FIG, "viz_line.png"), width = 3.2, height = 1.9)
}

viz_bar <- function() {
  d <- rd("viz_bar.csv")
  stopifnot(all(d$chart_kind == "bar"))
  d$x <- factor(d$x, levels = d$x)   # keep the query's ORDER BY
  p <- ggplot(d, aes(x, y)) +
    geom_col(width = 0.6, fill = BRIEF_HILITE) +
    geom_text(aes(label = scales::dollar(y, accuracy = 1)), vjust = -0.5,
              family = BRIEF_FONT, size = 2.7) +
    scale_y_continuous(labels = scales::label_dollar(scale = 1e-3, suffix = "K"),
                       limits = c(0, max(d$y) * 1.14), expand = c(0, 0)) +
    labs(x = d$x_name[1], y = d$y_name[1]) +
    theme_brief(base_size = 8.5)
  save_brief(p, file.path(FIG, "viz_bar.png"), width = 3.2, height = 1.9)
}

# ---- 4. Validator outcomes ----------------------------------------------------
validator <- function() {
  d <- rd("validator.csv")
  d$sql <- ifelse(nchar(d$sql) < 62, d$sql, paste0(substr(d$sql, 1, 59), "..."))
  k <- nrow(d)
  d$y <- rev(seq_len(k))
  col <- ifelse(d$outcome == "allowed", BRIEF_PAL[["teal"]], BRIEF_PAL[["brick"]])
  bands <- d[d$y %% 2 == 0, ]
  p <- ggplot(d) +
    geom_rect(data = bands, aes(xmin = 0, xmax = 10, ymin = y - 0.5, ymax = y + 0.5),
              fill = "#f4f5f7") +
    geom_text(aes(x = 0.1, y = y, label = sql), hjust = 0, family = "Consolas", size = 2.55,
              colour = BRIEF_INK) +
    geom_text(aes(x = 6.25, y = y, label = message), hjust = 0, family = BRIEF_FONT, size = 2.65,
              colour = col) +
    annotate("text", x = c(0.1, 6.25), y = k + 0.95, label = c("Input SQL", "Validator outcome"),
             hjust = 0, family = BRIEF_FONT, fontface = "bold", size = 2.85, colour = BRIEF_INK) +
    annotate("segment", x = 0, xend = 10, y = k + 0.55, yend = k + 0.55, colour = "#9a9a9a",
             linewidth = 0.35) +
    scale_x_continuous(limits = c(0, 10), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0.45, k + 1.3), expand = c(0, 0)) +
    theme_void(base_family = BRIEF_FONT) + theme(plot.margin = margin(2, 4, 2, 4))
  save_brief(p, file.path(FIG, "validator.png"), width = 6.5, height = 2.3)
}

# ---- 5. BIRD Mini-Dev: accuracy against the public baselines ------------------
MAIN_MODEL <- "openai/gpt-oss-120b"
CONFIG_LABEL <- c(full_schema = "Full schema", retrieved = "Retrieved schema",
                  self_correct = "Retrieved + self-correction")

bird_accuracy <- function() {
  a <- rd("bird_accuracy.csv")
  a <- a[a$model == MAIN_MODEL, ]
  lb <- rd("bird_leaderboard.csv")
  ours <- data.frame(label = paste0("gpt-oss-120b, ", tolower(CONFIG_LABEL[a$config])),
                     ex = 100 * a$ex, lo = 100 * a$lo, hi = 100 * a$hi, kind = "ours")
  base <- data.frame(label = lb$model, ex = lb$sqlite_ex, lo = NA, hi = NA, kind = "bird")
  d <- rbind(base, ours)
  d <- d[order(d$ex), ]
  d$label <- factor(d$label, levels = d$label)
  col <- c(ours = BRIEF_HILITE, bird = BRIEF_BASE)
  p <- ggplot(d, aes(ex, label)) +
    geom_errorbar(data = d[d$kind == "ours", ], aes(xmin = lo, xmax = hi), width = 0.28,
                  orientation = "y", colour = BRIEF_HILITE, linewidth = 0.45) +
    geom_point(aes(colour = kind), size = 2.1) +
    geom_text(aes(x = pmax(ex, hi, na.rm = TRUE) + 1.8, label = sprintf("%.1f", ex), colour = kind),
              hjust = 0, family = BRIEF_FONT, size = 2.45, show.legend = FALSE) +
    scale_colour_manual(values = col, labels = c(bird = "BIRD 2026 baseline (500 questions)",
                                                 ours = "This pipeline (120 questions, 95% CI)")) +
    scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 20), expand = c(0, 0)) +
    coord_cartesian(clip = "off") +
    labs(x = "Execution accuracy on BIRD Mini-Dev SQLite (%)", y = NULL) +
    theme_brief(base_size = 8.5, grid = "x") +
    theme(axis.line.x = element_blank())
  save_brief(p, file.path(FIG, "bird_accuracy.png"), width = 6.5, height = 3.1)
}

# ---- 6. Where accuracy is lost: retrieval misses and the error taxonomy -------
bird_breakdown <- function() {
  s <- rd("bird_retrieval_split.csv")
  s <- s[s$model == MAIN_MODEL & s$config != "self_correct", ]
  s$split <- ifelse(s$split == "all_gold_tables_retrieved",
                    sprintf("Retriever kept every\nneeded table (n = %d)", s$n),
                    sprintf("Retriever missed a\nneeded table (n = %d)", s$n))
  s$config <- factor(CONFIG_LABEL[s$config], levels = CONFIG_LABEL[c("full_schema", "retrieved")])
  p1 <- ggplot(s, aes(split, 100 * ex, fill = config)) +
    geom_col(position = position_dodge(width = 0.7), width = 0.62) +
    geom_text(aes(label = sprintf("%.0f%%", 100 * ex)), position = position_dodge(width = 0.7),
              vjust = -0.45, family = BRIEF_FONT, size = 2.5) +
    scale_fill_manual(values = c(BRIEF_BASE, BRIEF_HILITE)) +
    scale_y_continuous(limits = c(0, 42), expand = c(0, 0), labels = function(x) paste0(x, "%")) +
    labs(x = NULL, y = "Execution accuracy") +
    theme_brief(base_size = 8, grid = "y")

  e <- rd("bird_errors.csv")
  nice <- c(schema_linking = "Schema linking", wrong_filter = "Wrong filter",
            wrong_join = "Wrong join", wrong_aggregation = "Wrong aggregation",
            output_shape = "Output shape", other = "Other")
  e$category <- nice[e$category]
  e <- e[order(-e$count), ]
  e$category <- factor(e$category, levels = rev(e$category))
  p2 <- ggplot(e, aes(count, category)) +
    geom_col(width = 0.62, fill = BRIEF_HILITE) +
    geom_text(aes(label = count), hjust = -0.4, family = BRIEF_FONT, size = 2.5) +
    scale_x_continuous(limits = c(0, max(e$count) * 1.18), expand = c(0, 0),
                       breaks = seq(0, max(e$count) + 1, 2)) +
    labs(x = sprintf("Failures in a random sample of %d", sum(e$count)), y = NULL) +
    theme_brief(base_size = 8, grid = "x") +
    theme(axis.line.x = element_blank())
  save_brief_row(list(p1, p2), file.path(FIG, "bird_breakdown.png"), width = 6.5, height = 2.4,
                 widths = c(1.15, 1))
}

# ---- 7. Paired differences between configurations ----------------------------
bird_paired <- function() {
  d <- rd("bird_paired.csv")
  d <- d[d$model == MAIN_MODEL, ]
  nice <- c(retrieved_vs_full = "Retrieved minus full schema",
            self_correct_vs_retrieved = "Self-correction minus retrieved",
            self_correct_vs_full = "Self-correction minus full schema")
  d$comparison <- factor(nice[d$comparison], levels = rev(nice))
  p <- ggplot(d, aes(100 * diff, comparison)) +
    geom_vline(xintercept = 0, colour = "#9a9a9a", linewidth = 0.35) +
    geom_errorbar(aes(xmin = 100 * lo, xmax = 100 * hi), width = 0.25, orientation = "y", colour = BRIEF_HILITE,
                   linewidth = 0.45) +
    geom_point(colour = BRIEF_HILITE, size = 2) +
    geom_text(aes(label = sprintf("%+.1f pts", 100 * diff)), nudge_y = 0.33, family = BRIEF_FONT,
              size = 2.5) +
    scale_x_continuous(limits = c(-15, 10), labels = function(x) paste0(x, " pts")) +
    labs(x = "Difference in execution accuracy, paired bootstrap 95% CI (120 questions)", y = NULL) +
    theme_brief(base_size = 8.5, grid = "x") +
    theme(axis.line.x = element_blank())
  save_brief(p, file.path(FIG, "bird_paired.png"), width = 6.5, height = 1.9)
}

architecture()
bank_composition()
bird_accuracy()
bird_breakdown()
bird_paired()
viz_line()
viz_bar()
validator()
