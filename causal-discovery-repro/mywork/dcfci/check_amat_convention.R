# check_amat_convention.R —— 用独立噪声的正确模拟，判定 pcalg 的 amat 端点编码约定
# 真图：V1→V3←V2（V3 是碰撞点），V3→V4；噪声独立标准正态
set.seed(42)
p <- 4; n <- 5000
g <- matrix(0, p, p); g[1,3] <- 1; g[2,3] <- 1; g[3,4] <- 1
colnames(g) <- rownames(g) <- paste0("V",1:p)

X <- matrix(rnorm(n*p), n, p)                 # 独立标准正态噪声
for (i in 1:p) {                              # X_i = sum(parents) + noise_i
  pa <- which(g[,i] != 0)
  if (length(pa)) X[,i] <- X[,i] + X[,pa,drop=FALSE] %*% g[pa,i]
}
colnames(X) <- paste0("V",1:p)
dat <- data.frame(X)

cat("=== 真图（行是因、列是果，1 表示 i->j）===\n"); print(g)
cat("\n=== 边缘相关（应当只有 V1-V3, V2-V3, V3-V4 有关）===\n")
print(round(cor(dat), 3))

dat_file <- file.path(tempdir(), "conv_test.csv")
out_file <- file.path(tempdir(), "conv_test_pag.csv")
write.csv(dat, dat_file, row.names = FALSE)

r <- system2("D:/develop/R/R-4.6.2/bin/x64/Rscript.exe",
             c("D:/code/causal-discovery-repro/mywork/dcfci/dcFCI_worker.R",
               dat_file, out_file, "0.05", "0.3"), stdout = TRUE, stderr = TRUE)
cat("\n=== worker 输出 ===\n"); cat(paste(r, collapse="\n"), "\n")

pg <- as.matrix(read.csv(out_file, row.names = 1))
cat("\n=== dcFCI 输出的 PAG（pcalg amat 编码）===\n"); print(pg)
cat("\n=== 逐对读端点 ===\n")
for (i in 1:(p-1)) for (j in (i+1):p) {
  a <- pg[i,j]; b <- pg[j,i]
  if (a!=0 || b!=0) cat(sprintf("  V%d—V%d : amat[%d,%d]=%d  amat[%d,%d]=%d\n", i,j, i,j,a, j,i,b))
}
cat("\n=== 判定 ===\n")
cat("真图 V1→V3、V2→V3、V3→V4；V3 端应为箭头(2)\n")
cat("V1—V3: amat[1,3]=", pg[1,3], "  amat[3,1]=", pg[3,1], "\n")
cat("V3—V4: amat[3,4]=", pg[3,4], "  amat[4,3]=", pg[4,3], "\n")
if (pg[1,3]==3 && pg[3,1]==2) {
  cat("=> amat[i,j] 记的是 **j 端** 标记；amat[i,j]=2 且 amat[j,i]=3 表示 i→j\n")
} else if (pg[1,3]==2 && pg[3,1]==3) {
  cat("=> amat[i,j] 记的是 **i 端** 标记；amat[i,j]=2 且 amat[j,i]=3 表示 j→i\n")
} else {
  cat("=> 出现圆头等其它情况\n")
}
