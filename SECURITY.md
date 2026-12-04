# Security Policy

## 报告漏洞

请通过[GitHub 私下报告](https://github.com/kmld1/yuzhu-lab/security/advisories/new)渠道联系维护者。不要在公开 issue 中粘贴
Token、凭据、评测题目、评测答案或可利用细节。

报告中请包含：

- 受影响版本/commit；
- 复现步骤；
- 影响范围；
- 是否涉及评测数据、凭据或代码执行。

## 支持范围

本仓库是 `PUBLIC_SOURCE_ONLY` 发布版本；不提供托管服务，不承诺 SLA。

## 安全模型

### 已实现

- 工作区路径限制：拒绝 `..`、绝对路径逃逸、UNC/设备路径、ADS、
  junction/symlink 逃逸；
- 评测来源准入：`eval/` 与评测生成/评分脚本在 RAG、文件工具、ContextBuilder、
  Hindsight 与 MCP 中被拒绝；
- 缺失或无法确认的 citation/来源 fail closed；
- 写入受保护路径被拒绝；
- 命令执行默认关闭，需显式 `--allow-execute`；
- destructive 操作需要显式批准；
- Adapter 哈希校验 fail closed；
- MCP stdout 仅承载 JSON-RPC，日志写 stderr；
- MCP 子进程不继承服务器 stdin（`stdin=DEVNULL`, `close_fds=True`）。

### 不提供

- **不是 OS 级沙箱**。路径策略是进程内检查；恶意代码仍拥有当前用户权限。
- 不隔离外部模型端点；端点侧日志与数据策略由端点运营方决定。
- 不提供多租户隔离、网络隔离或内核级执行隔离。
- 不保证第三方依赖自身没有漏洞。

## 部署建议

1. 使用专用低权限账户运行；
2. 只读任务使用只读工作区；
3. 需要执行时使用一次性工作区，并显式开启 `--allow-execute`；
4. 不要把 Token 写入配置、日志、测试夹具或 workspace；
5. 不要把评测数据放在可被 Agent 读取的 workspace；
6. 定期更新依赖并关注上游安全公告；
7. 对公开部署启用网络访问控制与审计。

## 评测完整性

- 旧 RAG 索引可能包含评测资产，不得继续用于评测；
- 修复前的评测结果不能视为干净成绩；
- 新索引必须在来源准入开启的情况下重建；
- 当前没有独立 heldout。

## 凭据

本仓库不包含凭据。凭据轮换、DPAPI/密钥管理、ACL 收紧与历史日志整改由部署方
负责。