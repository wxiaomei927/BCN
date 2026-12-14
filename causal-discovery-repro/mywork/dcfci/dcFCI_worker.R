# dcFCI_worker.R —— 单次执行器（在 R 4.6.2 里跑）
#
# 用法：
#   Rscript dcFCI_worker.R <输入数据csv> <输出PAG矩阵csv> [alpha] [pH0ThreshMin]
#                              [pH0ThreshMax] [list.max] [m.max] [run_parallel]
#
# 输入 CSV：第一行表头是变量名，每行一个样本（全部连续变量）
# 输出 CSV：PAG 的邻接矩阵，行列名与输入变量名一致，pcalg 端点编码
#            0=无边 1=圆头 2=箭头 3=尾
#
# 计时口径：与其他方法一致，只计算法本体。
#   TIMING libs=  加载 dplyr/dcFCI/FCI.Utils
#          read=  读 CSV
#          algo=  dcFCI 算法本体   <-- 这一项计入 runtime
#
# 由 mywork/1022/_worker.py 等通过 subprocess 调用，不单独使用。

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("用法: Rscript dcFCI_worker.R <输入数据csv> <输出PAG矩阵csv> [alpha] [pH0ThreshMin] [pH0ThreshMax] [list.max] [m.max] [run_parallel]")
}
in_csv <- args[1]
out_csv <- args[2]
alpha          <- if (length(args) >= 3) as.numeric(args[3]) else 0.05
pH0ThreshMin   <- if (length(args) >= 4) as.numeric(args[4]) else 0.3
pH0ThreshMax   <- if (length(args) >= 5) as.numeric(args[5]) else 1
list_max       <- if (length(args) >= 6) as.numeric(args[6]) else 1500
m_max          <- if (length(args) >= 7) as.numeric(args[7]) else Inf
run_parallel   <- if (length(args) >= 8) as.logical(args[8]) else FALSE

t_script <- Sys.time()

# 抑制 R 默认打开的 PDF 绘图设备（否则每次运行都会在工作目录留下 Rplots.pdf）
if (interactive() == FALSE) pdf(NULL)

suppressPackageStartupMessages({
  # dplyr 必须显式 attach：dcFCI 的 R/score_utils.R 第 299 行直接调用 bind_rows()，
  # 但它的 NAMESPACE 里没有 import dplyr，这是官方包的打包缺陷。
  # 这里只是调用方把 dplyr 挂上，不改动官方任何代码。
  library(dplyr)
  library(dcFCI)
  library(FCI.Utils)
})

if (run_parallel) {
  suppressPackageStartupMessages({
    library(future)
    library(future.apply)
  })
  # Windows 上 multicore 不可用（不能 fork），必须用 multisession
  n_cores <- max(1L, parallel::detectCores() - 1L)
  future::plan(future::multisession, workers = n_cores)
}

t_libs <- Sys.time()

dat <- read.csv(in_csv, check.names = FALSE)
vars_names <- colnames(dat)

t_read <- Sys.time()

# suffStat 结构参照 FCI.Utils::getMixedCISuffStat，
# 但连续高斯场景下把 retall 置 TRUE（gaussianCITest 返回 list(p=...)），
# method 置 "gaussian"（非 nnGCM 分支）。
suffStat <- list(
  dataset = dat,
  covs = dat[, character(0), drop = FALSE],
  rand_varnames = character(0),
  n = nrow(dat),
  retall = TRUE,
  symmetric = TRUE,
  comb_p_method = "tsagris18",
  packages_list = character(0),
  types = sapply(dat, class),
  method = "gaussian",
  verbose = FALSE
)

# 连续高斯的条件独立性检验：卡方似然比检验（FCI.Utils::gaussianCITest）
indepTest <- FCI.Utils::gaussianCITest

log_dir <- file.path(tempdir(), "dcfci_logs")
dir.create(log_dir, showWarnings = FALSE, recursive = TRUE)

t_before_algo <- Sys.time()

res <- dcFCI::dcFCI(
  suffStat, indepTest, vars_names,
  alpha = alpha,
  m.max = m_max,
  verbose = FALSE,
  sel_top = 1,
  run_parallel = run_parallel,
  allowNewTests = TRUE,
  list.max = list_max,
  pH0ThreshMin = pH0ThreshMin,
  pH0ThreshMax = pH0ThreshMax,
  log_folder = log_dir
)

t_algo <- Sys.time()

if (is.null(res$top_dcPAGs) || length(res$top_dcPAGs) == 0) {
  cat("ERROR: dcFCI 没有返回任何候选 PAG\n")
  cat("error_message:", res$error_message, "\n")
  quit(status = 1)
}

best <- res$top_dcPAGs[[1]]$amat
best <- as.data.frame(best)
write.csv(best, out_csv, row.names = TRUE)

secs <- function(a, b) as.numeric(difftime(b, a, units = "secs"))

cat(sprintf("TIMING libs=%.3f read=%.3f algo=%.3f\n",
            secs(t_script, t_libs), secs(t_libs, t_read), secs(t_before_algo, t_algo)))
cat(sprintf("OK 耗时=%.3f秒 候选数=%d 处理轮数=%s 评分=%s\n",
            secs(t_before_algo, t_algo),
            length(res$allPAGList),
            res$order_processed,
            paste(round(as.numeric(res$top_scoresDF[1, 1:min(3, ncol(res$top_scoresDF))]), 4),
                  collapse = ",")))
