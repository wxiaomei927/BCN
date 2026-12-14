# 第二批：归档包（DOT / BFF / MXM）+ 重型 CRAN 依赖（SEMgraph / brms）
options(warn = 1)
log <- function(...) cat(sprintf("[%s] ", format(Sys.time(), "%H:%M:%S")), ..., "\n", sep = "")
ARCH <- "https://mirrors.tuna.tsinghua.edu.cn/CRAN/src/contrib/Archive"

install_from_archive <- function(pkg, ver) {
  dest <- file.path(getwd(), paste0(pkg, "_", ver, ".tar.gz"))
  url <- sprintf("%s/%s/%s_%s.tar.gz", ARCH, pkg, pkg, ver)
  log("下载 ", basename(dest))
  ok <- tryCatch({
    utils::download.file(url, dest, mode = "wb", quiet = TRUE)
    file.exists(dest) && file.size(dest) > 1000
  }, error = function(e) FALSE)
  if (!ok) { log("!! 下载失败: ", pkg); return(FALSE) }
  log("安装 ", pkg, " ", ver)
  tryCatch({
    install.packages(dest, repos = NULL, type = "source",
                     dependencies = c("Depends", "Imports", "LinkingTo"))
    pkg %in% rownames(installed.packages())
  }, error = function(e) { log("!! 安装失败: ", pkg, " -> ", conditionMessage(e)); FALSE })
}

if (!("DOT" %in% rownames(installed.packages()))) {
  v <- tryCatch({
    d <- read.csv(url("https://mirrors.tuna.tsinghua.edu.cn/CRAN/src/contrib/Archive/DOT/",
                      type = "source"), sep = "\t")
    sort(sub("^DOT_", "", sub("\\.tar\\.gz$", "", d[d[, 1] == "DOT", "Version"])))[1]
  }, error = function(e) "1.6.1")
  log("DOT 归档版本: ", v)
  install_from_archive("DOT", v)
}

heavy <- c("SEMgraph", "brms")
log("安装重型 CRAN 包: ", paste(heavy, collapse = ", "))
install.packages(heavy, dependencies = c("Depends", "Imports", "LinkingTo"))

if (!("BFF" %in% rownames(installed.packages()))) {
  install.packages(c("BSDA", "hypergeo", "gsl"),
                   dependencies = c("Depends", "Imports", "LinkingTo"))
  install_from_archive("BFF", "3.0.1")
}

if (!("MXM" %in% rownames(installed.packages()))) {
  mxm_deps <- c("lme4", "doParallel", "relations", "visNetwork",
                "energy", "geepack", "bigmemory", "coxme", "Hmisc")
  install.packages(mxm_deps, dependencies = c("Depends", "Imports", "LinkingTo"))
  install_from_archive("MXM", "1.5.5")
}

ip <- rownames(installed.packages())
log("第二批结束，已装包数: ", length(ip))
for (p in c("DOT", "SEMgraph", "brms", "BFF", "MXM")) {
  log(sprintf("  %-10s %s", p, if (p %in% ip) "OK" else "缺失"))
}
