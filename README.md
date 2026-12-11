---
title: Vertex2OpenAI Express Adapter
emoji: 🔄
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# Vertex2OpenAI Express Adapter

Vertex2OpenAI 是一个 **OpenAI API 兼容代理**。它对外提供 OpenAI 风格的 `/v1/chat/completions` 与 `/v1/models` 接口，对内支持三条上游通道调用 **Google Agent Platform（原 Vertex AI）的 Gemini 模型**：

- **Express API Key（标准模式）**：用官方 `google-genai` SDK + `VERTEX_EXPRESS_API_KEY` 调用。
- **Cookie 直连反代模式**：用 Google Cloud 控制台 Cookie + Project ID 直连控制台私有 `batchGraphql` 接口（无需浏览器）。
- **服务账号（Vertex SA）**：用 Google Cloud **服务账号 JSON** 走标准 Vertex AI 认证（Bearer token），由 `google-genai` SDK 内部完成 OAuth2 JWT-bearer 换 token。

> 管理控制台 UI 名为 **agentplatform2api**；仓库/镜像名仍沿用 `Vertex2OpenAI`。
>
> 开发与维护边界见 [DEVELOPMENT.md](DEVELOPMENT.md)，其中说明输入搬运与顶部注入的独立语义。
>
> 📌 **说明**：Google 已将 Vertex AI 更名为 **Agent Platform**，文档表述已同步（历史标识符如环境变量 `VERTEX_EXPRESS_API_KEY`、SDK 参数 `vertexai=True`、文件名 `vertexModels.json` 为兼容性保留）。**无头浏览器（Playwright）模式已移除**，由更轻量的 Cookie 直连模式完全替代。

## 功能特性

- **三上游通道，一键切换**
  - Express API Key：多 Key 随机或轮询调用官方 SDK。**控制台可在线增删 Key 列表**（无需改 compose 重启），保存后热生效；未在控制台配置时回落环境变量。
  - Cookie 直连反代：Cookie + SAPISIDHASH 直连 `batchGraphql`，走网页端配额（含最新预览模型），真流式、防 60s 超时。**支持多 Cookie 账号**（每账号 = 一份 Cookie + 一个 Project ID），按「多 Key 轮询」开关轮询或随机选号，同一请求内恒用同一账号（快照隔离不串号）。**注意：走的是私有接口，见下方风险提示。**
  - **服务账号（Vertex SA）**：Google Cloud 服务账号 JSON 认证，走标准 Vertex AI 端点（与 Express 同一套 generateContent，用 Bearer token）。**支持多服务账号**，按轮询/随机选号、请求级快照不串号；区域默认 `global`。适合"有项目配额、想按项目维度管理"的场景。
  - **混合自动（四标签页可配）**：通道页分 **Express / Cookie / 服务账号 / 混合自动** 四个标签页；「混合自动」页可**开关 3 个参与通道、调整优先级顺序、选择固定优先级或三渠道随机调度、设置每通道独立重试次数**（熔断仍按通道独立计数）。
- **OpenAI 兼容接口**：`GET /v1/models`、`POST /v1/chat/completions`。
  也支持按渠道固定入口（适合把 OpenAI 客户端的 `base_url` 直接设为对应路径）：
  `/<channel>/v1`，其中三个简短渠道名为 `express`（Express API Key）、`cookie`（Cookie 直连）、`vertex`（服务账号 SA）。
  例如 `http://127.0.0.1:8050/vertex/v1`；该前缀下同时提供 `/models` 与 `/chat/completions`。
  不使用前缀时，`/v1` 仍完全按控制台当前通道策略执行。
- **raw 纯净入口**：`POST /raw/v1/chat/completions` 与 `GET /raw/v1/models`，固定走服务账号（Vertex SA），**只做 OpenAI ↔ Gemini 协议转换**，跳过全部提示词改写。保留 `fake-` 假流式、`-search` 搜索后缀、工具调用签名哨兵、Gemini 3.x 轮次兜底、schema 校验、`BLOCK_NONE` 安全阈值与完整的 SA 额度保护。详见下方「raw 纯净入口」。
- **管理控制台（浅色风格，静态 HTML/JS，免构建）**
  - **仅密码登录**：打开根路径 `/`，输入密码（即 `API_KEY`）即可，无需账号。
  - 标准模式 / Cookie 直连 / 服务账号 / **混合自动（三通道故障转移）** 在线一键切换。
  - 在线热更新并保存 Google Cookie 与 Project ID；智能解析 `Cookie-Editor` 导出的 JSON / Header String；自动从整条控制台 URL 提取 Project ID。
  - **模型参数面板**：按所选模型显示其支持能力，并在线调整思考强度、生图分辨率与比例、采样默认值、输入图压缩、重试、假流式/轮询/安全分显示、预填充兼容模式（详见下文）。
  - **可配置输入搬运**：从客户端用自定义 XML 包裹的最新输入中提取载荷，追加到前一条 assistant 消息尾部，并替换 user 消息；支持“不开 / 只在假流开 / 无论真假流都开”三态。标签与占位语都留空默认，必须由控制台显式配置。仅搬到本轮之前最近的纯文本普通 assistant；不跨过另一条 user、工具调用或工具结果寻找更早回复，配对不明确时保留原请求。
  - **历史工具承载**：独立全局选项 `history_tool_mode` 提供 `off`（默认）、`fake_stream_only`（按 `fake-` 模型前缀）、`all`。fake- 生效请求将原 system 与文字上下文按角色顺序放入 `context` 描述，用两组工具示范交接最新输入，要求通过 `sanbox_rp_content` 输出。上游采用 `ANY` 模式但不限定单个函数，保留正文与 `context` 两个声明的可见性；若只允许正文函数，上游可能排除承载上下文的 `context` 描述。回复仍严格要求单次正文工具调用：实际返回 `context` 或混合调用按协议失败，不自动执行或循环；不叠加输入搬运，尾部 assistant 按原顺序保留在上下文描述中，不再提升为最新输入后的生成引导；控制台预填充仍仅作生成引导，不机械拼回回复。最后一条 user 含唯一完整且非空的 `<Master_input>...</Master_input>` 时，仅将块内文本作为本轮输入交接，整条原文仍保留在描述中；没有该标签则交接整条 user，重复、残缺或空块返回 400，不猜选历史中的标签。控制台可编辑 `history_tool_template` JSON 字段数组（名称、说明、顺序、必填、包裹标签）：默认 `planning`、`content` 必填且非空，`extra` 可选；规划/正文还原为对应标签，已完整包裹时不重复添加，附加内容原样追加。正文 `content` 必须保留且必填。参数损坏、缺必填字段或未调用正文工具不会标为成功；fake- 生效请求中的客户端工具声明和工具调用历史返回 400。非 fake 生效请求保留原中间历史承载、首 system/最新 user/预填充及真实工具历史保护。自动启用正文工具抗截断；图片、文件或生图模型在发上游前返回 400。仅支持 Express / SA，Cookie 生效请求明确返回 400。顶部注入最后执行，不参与历史搬运。
  - **顶部注入**：将控制台持久化的自定义方案正文原样放在请求 `messages` 首位；可选 system / AI / user 身份，总开关只有打开/关闭。随机抽取独立提供关闭、全部随机、仅 Express/Cookie 随机三态；第三态下实际 SA 路由仍注入固定方案。另有「仅对 fake- 请求注入」复选框（默认不勾）：勾选后只有模型名带 `fake-` 前缀的请求注入，其余请求原样转发，开头不变，上游隐式上下文缓存不受影响（实测随机方案会让命中率大幅下降）。它不读取、复制或替换 user 输入，不解析 `{{input}}` 等宏，与输入搬运完全独立。
  - **实时监控**：运行日志推流（含**持久化历史回放** + 「📌 自动滚动」开关）、健康度图表（成功/错误环形占比，重试单列展示，避免把“额外尝试”误画成请求结果）、**Token 用量统计已持久化**（`STATE_DIR/stats.json`，重建容器不丢）+ **每日趋势堆叠柱状图**（7/30 天切换；稀疏日期自动补齐窗口、Prompt/Completion 双色分层、悬停/聚焦查看每日明细）+ **缓存命中率**（隐式上下文缓存 90% 折扣是否生效，命中即省钱）+ **估算美刀花费**（按官方按量价，见下方「用量与花费统计」）。Token 比例条按真实数值动态渲染；Cookie 私有接口通常不返回可靠用量，token/缓存/花费统计仅标准 Express / 服务账号通道计入。
  - **防截断（Anti-Truncation）**：下游请求体加 `"anti_truncation": true`（字段名可在控制台自定义）即对**该请求**启用"合成传输工具"包装——指示模型把最终回答放进工具参数输出，绕开重提示词场景（酒馆复杂预设/长历史）下的回答截断，代理透明还原为 `assistant.content`，真实工具调用不受影响（仅文本/Chat 模型适用）。合成工具名默认稳定为 `sanbox_rp_content`，与真实工具同名时使用确定性数字后缀避让，避免随机名称破坏上游隐式缓存；缓存仍由上游尽力提供，不保证每次命中。请求体不带启用字段（或值不为 true）时完全不改写请求。
    - **真流式增量下发**（默认开，控制台可关）：请求上游把工具参数**分片**返回（`stream_function_call_arguments`），合成正文因此**逐片实时输出**——实测同一请求由"憋到最后一次性刷全文"（1 个分片、首字≈总时长）变为 24 个分片、**首字提前约 8 秒**。上游若不接受该字段（老模型/区域），代理会**自动降级**为整段下发并打一行告警，功能不受影响。
    - **真流式缓冲阈值**（默认 `0` = 直通）：`0` 时普通正文立刻下发；大于 0 时按实际 UTF-8 字节数有限缓冲，达到阈值立即放行。普通或合成正文一旦对外输出即锁定该通道，另一通道被抑制，不拼接两份回答；缓冲未放行前可优先选择合成正文。
    - **完整性契约**：抢救出部分文字不等于参数完整或上游正常结束。`length` / `content_filter` 不被工具恢复覆盖；正常结束但合成参数未闭合、字段非法或重复时明确报告协议错误。增量合成参数只接受 `$.content`；正文仍逐片输出，不等待全文。合成调用显式给出 `FunctionCall.will_continue=false` 时，以整个调用的结束边界闭合正文参数，无需 `PartialArg` 重复结束标记。按[官方增量协议](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tools/function-calling#streaming_function_call_arguments)，该字段省略也表示末片：为兼容部分上游中间片同样省略的情况，代理保留逐片输出，在原生 `STOP` 且最后一片省略该字段时确认闭合；若 `$.content` 已明确结束而上游省略调用关闭帧，可在原生 `STOP` 补足传输收尾。**Hydrogen 特例**：实测它也可能省略全部关闭标记；仅 `gemini-4-hydrogen` 的真流式单字段合成正文、无真实工具调用、已输出合法正文且原生 `STOP` 时允许兼容结束，并警告“结构完整性未经确认”，诊断为 `compat_stop` / `structurally_complete=false`，不等待全文、不伪造结构完整。其他模型仍拒绝未闭合流；所有模型的缺正文、悬空 Unicode、非法参数、上游错误、断线或缺失正常终态均不转成功。
    - 真实工具参数仅在路径和调用完整闭合后下发，保留 ID、顺序和思考签名；损坏或未闭合调用不再伪装成 `{}`。抗截断真流式目前支持单候选、串行完整调用，交错调用与多候选明确拒绝，避免串片。已出流异常发送错误 SSE 后收尾，不重试或续写。
    - 完整性日志仅追加固定状态（未启用、跳过、未调用、还原、部分抢救、完整性失败、取消）、布尔值、正文通道和原生结束原因，完整性诊断摘要直接展示原生结束原因、结构完整性与参数／调用闭合标志，复制日志也保留这些值；不记录正文或参数。增量能力仍沿用现有进程级降级（重启恢复），尚未引入按模型/凭据的能力缓存。
  - **模型列表手动管理**：模型列表**不再自动拉取**远程配置（曾启动时 + `/v1/models` 每 3600s 自动刷新）；控制台「🌐 获取远程模型」手动刷新（结果持久化到磁盘）、「📝 编辑模型」弹窗添加/删除**自定义模型**（持久化，合并进 `/v1/models`）。
  - **渠道探活**（「通道与凭证」页顶部独立卡片）：一键检查**每一条**凭证现在还能不能用，解决"正式请求只告诉你这次失败了，不告诉你是哪条凭证坏了"。每条凭证两级判定：先本地结构校验（复用保存凭证时的同一套校验函数，零消耗、不合格就不发请求），再真发一次最小上游请求（`max_output_tokens=1`）。逐条列出 ✅/❌、耗时与失败归因（限流 / 权限计费 / Cookie 失效 / 项目未开计费 分开报，而不是笼统一句 403）。Cookie 通道走与正式请求**逐字同构**的 `batchGraphql` 请求体与解析器——HTTP 200 里包着的 GraphQL 错误信封同样判失败，不会误报通过。**只读**：不写状态文件、不进 Client 复用池、不碰熔断计数、不计入请求统计；并发 4、单条 20s 超时 + 26s 硬兜底，生图模型自动排除。手动触发，不做后台定时。
- **Gemini 能力与适配**
  - 文本对话、流式（SSE）与非流式。
  - OpenAI tools / function calling ↔ Gemini function calling 适配（含 Gemini 3.x 多轮所需的 thought signature 编解码）；Express 与 Cookie 直连通道均支持自定义函数声明、调用与结果回传。
  - **安全分类对齐**：三条通道下发同一套安全设置（`HARM_CATEGORY_HATE_SPEECH`、`DANGEROUS_CONTENT`、`SEXUALLY_EXPLICIT`、`HARASSMENT`、`JAILBREAK`），阈值最宽松，避免通道间行为不一致。
    > 📌 **更正**：早期版本曾把"有思考、正文为空"归因于 Cookie 通道缺少 `HARM_CATEGORY_JAILBREAK`。这个解释是错的——按官方文档，**越狱分类器默认就是关闭的**，要打开必须显式把该分类的阈值设成具体的拦截值；不下发它不会启用任何过滤，下发 `OFF` 也只是空操作。该现象的真实成因见下方"3.6-flash 只返回思考"一节（前端恒发 `reasoning_effort=xhigh` 导致原生思考在 HIGH 档跑飞/被截断）。
  - **上游错误如实透传**：模型在当前项目/区域不可用（404）、权限不足（403）、参数非法（400）等，会以对应 HTTP 状态码 + OpenAI 错误格式返回，而非笼统的 500。
  - Google Search 增强：**文本模型**在模型名后加 `-search` 后缀按需开启。
  - 自动保留 Gemini 思考过程（Thinking），以 `reasoning_content` 返回。
  - 生图模型：输入图压缩、按模型的比例白名单校验、4K 等分辨率、图片输出转 Markdown data URL；生图强制"假流式"整块输出，避免超大 base64 卡死前端。
  - **按模型能力自动裁剪参数**：不同模型支持的参数不同，代理会自动移除目标模型不支持的参数以避免 400（详见"控制台与模型参数"）。
  - **自动退避重试**：三条通道均内置 429/拥堵自动退避重试，**次数与间隔可在控制台调整**（默认约 10 次；混合自动里还可按通道独立设重试次数）。流式模式下，连接建立即发送 SSE 心跳、且退避等待期间持续发送心跳，避免前端因长时间无数据（如 3.1-pro 频繁 429）而**超时断开**。
  - **重试换凭证（服务账号通道）**：遇到限流、服务暂不可用或本地余额不足等可重试故障，在原重试次数和退避时间内优先换用本次尚未尝试、预算可用且不在冷却中的 SA；无备用时沿用当前凭证重试。适用非流、假流和未输出正文／工具的真流；已出流不重发，原生工具协议错误不触发换号。熔断按实际凭证记，健康凭证不受其他凭证冷却影响；换到其他项目时原有会话绑定在临时故障下保留，额度仍逐次预留和结算。
  - **预填充智能兼容**：自动处理"以 model 轮次结尾"被新模型拒绝（400）的问题（详见下文）。
  - **断连即停**：客户端断开后立即停止上游调用与重试。
- **中文运行日志**：密钥轮询、上游调用、重试退避、权限报错、Token 统计等均为中文实时说明。
  - **按请求分组**：每个 `/v1/chat/completions` 请求在路由入口分配一个 `request_id`（形如 `r3f9a0c12be`，不含凭证或用户信息），同一请求的预检、上游调用、重试、故障转移、用量与结束日志共享它，并发的同模型请求不会串组。控制台「运行日志」一组一个请求、可折叠：摘要显示开始时间、短 ID、模型、真流式/假流式/非流式、通道、当前阶段、状态（进行中 / 成功 / 失败 / 取消 / 未知）、慢请求标记、重试与切换次数、总耗时；右侧「复制」一键复制该组全部日志（含完整请求 ID，不受当前筛选影响）；展开看时间线。真流式与 Cookie 等没有通道级结论的流式路径按下发的 SSE 判定结果：出现错误块记失败，正常收到 `[DONE]` 记成功，两者都没有才记未知。系统日志与旧格式日志放在「系统与未关联日志」区，缺开始或结束记录的组标「记录不完整」，不推断结果。关键词与级别筛选会命中折叠组内的日志；「清空」只清当前页面，不删磁盘日志，重连后也不重放已清空的记录。
  - **结构化日志传输**：`/stream-logs`（仍需控制台登录）每帧是 JSON 信封（`schema_version: 1`，含 `event_id`、`request_id`、`event_type`、`message` 等），先补发磁盘尾部与内存历史，再发 `replay_complete`，之后推送实时日志；同一 `event_id` 在落盘、内存与实时推送中一致，前端据此去重。订阅队列溢出时下发 `dropped` 提示。磁盘日志 `vertex2openai.log` 仍是可读文本，结构化记录在行尾附 ` #v2o:{…}` 元数据，重启后仍能恢复分组；没有该标记的旧行按旧文本显示。

## SA 共享额度保护

- 每个手动指定的额度账号共用 **295 USD 本地保护线**。未挂载的凭证继续使用按 `client_email` 识别的独立账本；同一凭证换私钥或删后重加不会重置金额、日期或归属。不同凭证仍分别使用各自的项目、区域和认证，不按邮箱或项目自动归组，也不查询或修改 Google 结算绑定。
- 进入「通道与凭证 → 服务账号」：已有凭证点「挂到其他额度账号」；新增凭证可在「额度归属」选目标。先核对来源、目标及合并后的金额和日期，再点「确认共享额度」。新增时先保存凭证，取消仅取消合账；尚未初始化的凭证不会因此放行。一个账本只需确认一次历史花费。
- 合并整个来源组，保留两侧新增费用和未结算预留。历史基线默认相加；若账单重叠，可填写核对后的历史总额（不得低于较大基线或高于合计）。两份已记账的账本取较早起算日；未初始化凭证挂入已记账组时继承该组日期。预览后账本变化需要重新预览。
- **赠金日期熔断**：额度账号的初始日期默认首次录入当天（UTC），写入同一 SQLite 账本；已有凭证无法还原历史录入日，首次在控制台查看时以当天补建，必须自行校正。额度账号可以修改日期，密钥轮换/重加不重置，改日期不清零费用。Google [说明文档](https://docs.cloud.google.com/free/docs/free-cloud-features)写 90 天，[条款 1.3/4.2](https://cloud.google.com/terms/free-trial)写 3 个月，本地取「初始日 +90天」与「+3个日历月（月末夹取）」的较早日，**截止日 00:00 UTC 起拒绝新调用与重试**；UTC 是本项目保守工程约定，并非 Google 官方到期时区。起算日实际是试用结算账号创建/注册验证完成日，不是 SA 创建日，请按结算控制台核对。升级付费不会延长剩余赠金期限；Express 免费期是另一套规则，本功能不影响 Express/Cookie。
- **计费归零**：已初始化的额度账号可在控制台点「清理赠金额度计费归零」，一次清空整本账的历史已用、本代理新增与在途预留，$295 恢复可用；**赠金起算日与截止日不变**，到期仍按日期熔断。这是本代理账本的手动维护，不修改 Google 结算，也不代表真实赠金余额恢复；跳过核对金额的归零不做账本一致性检查。
- 账本位于 `STATE_DIR/sa_budget.sqlite3`，请与配置一起持久化和备份。SQLite 事务在每次上游尝试前预留输入和最大输出费用，并发共用剩余额度；重启保留未结算预留。失败重试单独记账，探活同样受额度保护并计费（原有“探活不计统计”不再表示 SA 免费）。
- 费用包含缓存、思考、长上下文、实际返回的流量等级、区域差价及支持的生图模型 IMAGE 输出 token；图片 token 从输出总数中扣除，避免重复收费。媒体输入计数不保证精确，预留采用保守上下文预算。没有可靠 usage、断流或费用不明确时保留预留，不按零消费释放。
- **这是本代理的保护账本，不是 Google 实时账单**：促销返还、共享免费搜索份额不提前抵扣，故可能提前停止。其他程序产生的费用无法自动同步。Google Search 按返回的查询数每次 $0.014 计费，**按用户选择结算后熔断**；搜索没有可控制的查询数上限，单次及并发搜索可能超过 $295。未知模型、没有可靠费率的内置工具和外部显式缓存明确拒绝，不能按免费放行。
- 已熔断或未初始化的 SA 在另有可用凭证时跳过；若某次请求需要的预留大于剩余额度则拒绝该次请求。额度不会因冷却到期而自动恢复。Express/Cookie 不受此账本限制。
- **升级与回滚**：首次生产合账前，暂停 SA 新请求并等待在途结算，备份配置及一致的 SQLite 账本。合并没有控制台拆分操作。旧版本不识别共享映射，实际合并后不可只降级程序；如必须恢复旧状态，先停流并核对备份后产生的费用，再恢复配对备份并补记差额。

## 参数兼容诊断（Express / Vertex SA）

- `gemini-3.8-flash` 的 `temperature/top_p/top_k/candidate_count` 始终剥离，控制台「强制保留」不能覆盖硬限制；完整资源路径、`fake-` 和 `-search` 别名同样生效。
- Gemini 3.6 Flash 起（与采样参数废弃同一版本边界）上游对自定义 `presence_penalty` / `frequency_penalty` 直接报错，Express/SA 一律剥离并记入转换诊断，「强制保留」不放回；3.5 及更早、2.5 照常透传。
- 跟随请求模式下，没有显式 `reasoning_effort` 且 `thinking_budget=0` 时，3.8 使用最低合法 `thinking_level=low`；显式 effort 优先，控制台强制/off 模式保持原契约。非零 budget 不猜测换算为 level。
- 默认只输出一次脱敏字段摘要日志。单次请求加 `"compatibility_report": true`，可在响应的 `extra_content.vertex2openai.conversion_report` 查看路径、动作、原因及通道；非流式附在 message，流式附在唯一结束块的 delta，失败附在 error。报告不保存字段值，不改变签名、usage 尾块和 `[DONE]` 顺序。Cookie 本轮未接入该报告。
- 新安装的内置目录包含 `gemini-3.8-flash`。已有 `STATE_DIR/models.json` 和自定义列表保持原样；升级后若列表没有 3.8，在控制台「编辑模型」添加即可。目录可发现不代表账号/区域已获得该型号权限。

## 快速开始（本地 Docker）

部署本分支请使用 `qyh9527/vertex2openai`，不要克隆原作者仓库或拉取原作者镜像（不含本分支功能）：

```bash
git clone https://github.com/qyh9527/vertex2openai.git
cd vertex2openai
```

自带 `docker-compose.yml` 使用 `ghcr.io/qyh9527/vertex2openai:latest`。编辑其中的初始环境变量：

```yaml
environment:
  - API_KEY=your_adapter_api_key
  - VERTEX_EXPRESS_API_KEY=your_vertex_express_api_key
```

启动：

```bash
docker compose pull
docker compose up -d
```

默认将宿主机 `8050` 映射到容器 `7860`。浏览器打开控制台并用密码（`API_KEY`）登录：

```text
http://localhost:8050
```

## 环境变量

| 变量 | 必填 | 默认值 | 说明 |
|---|---:|---|---|
| `API_KEY` | 是 | `123456` | 保护本代理的 Key，同时也是**控制台登录密码**。客户端请求用 `Authorization: Bearer <API_KEY>`。 |
| `VERTEX_EXPRESS_API_KEY` | 否 | 空 | Gemini Express Mode API Key，多个用英文逗号分隔。标准模式使用。**控制台可在线增删 Key 列表并持久化（`web_state.json`），保存后覆盖环境变量；未在控制台配置时环境变量作为兜底。** |
| `ROUNDROBIN` | 否 | `false` | 多 Express Key 轮询(`true`)或随机(`false`)。可在控制台热改。 |
| `FAKE_STREAMING` | 否 | `false` | 假流式开关：开启后 `/v1/models` 为每个模型注册 `fake-<模型名>` 条目，客户端选中即对该请求强制假流式（其余模型保持真实流式）；生图模型始终强制假流式。可在控制台热改。 |
| `FAKE_STREAMING_INTERVAL` | 否 | `1.0` | 假流式等待期间 keep-alive 间隔秒数。可在控制台热改。 |
| `MODELS_CONFIG_URL` | 否 | 仓库 `vertexModels.json` | 远程模型列表地址；修改远程文件后需在控制台手动刷新，无需重部署。 |
| `SAFETY_SCORE` | 否 | `false` | 是否把 Gemini safety ratings 附加到输出。可在控制台热改。 |
| `PROXY_URL` | 否 | 空 | 上游 HTTP/HTTPS/SOCKS 代理。 |
| `SSL_CERT_FILE` | 否 | 空 | 自定义证书路径。 |
| `VERTEX_BASE_URL` | 否 | 空 | **高级**：覆盖标准模式的上游 `base_url`，正常无需设置。要钉定区域请用控制台的「标准模式 location」（详见下方「标准模式的 location」）。 |
| `GOOGLE_COOKIE` | 否 | 空 | Cookie 直连模式的 Google Cookie（初始值，后续可在控制台更新）。 |
| `GOOGLE_PROJECT_ID` | 否 | 空 | Cookie 直连模式的 Project ID（初始值，后续可在控制台更新）。 |
| `VERTEX_SA_JSON` | 否 | 空 | 服务账号通道的 SA JSON（内联字符串；控制台未配账号时作兜底，也可直接在控制台粘贴）。 |
| `VERTEX_SA_FILE` | 否 | 空 | 服务账号通道的 SA JSON **文件路径**（docker 挂载常用；优先级低于 `VERTEX_SA_JSON`，两者都有时用内联）。 |
| `EXPERIMENT_FLAGS` | 否 | 空 | 可选：batchGraphql 的 `experimentFlagsBinary`，一般无需设置。 |
| `STATE_DIR` | 否 | `.` | `web_state.json` 的存放目录。用 Docker 时请指向挂载卷，否则重建容器会丢失全部设置与 Cookie。 |
| `ALLOW_DEFAULT_KEY` | 否 | 空 | 仅用于在公开托管环境（如 HF Space）临时放行默认 `API_KEY`，正常部署不要设置。 |

> 提示：`ROUNDROBIN`、`FAKE_STREAMING(_INTERVAL)`、`SAFETY_SCORE` 等环境变量仅作为**初始值**，运行时以控制台设置为准。

---

## 行为变更说明（整改后）

以下是相较早期版本的行为变化，升级时请注意：

| 项目 | 旧行为 | 新行为 |
|---|---|---|
| **思考档位兜底** | 非法档位一律抬到 `high`（Pro 上选 minimal 反而变 high） | 就近**向下**夹取：Pro 选 minimal → `low` |
| **`retry_max` 语义** | Express 通道当作总次数，设 0 时一次请求都不发 | 统一为「重试次数」，总请求数 = `retry_max + 1`，设 0 仍请求一次；取值钳到 0–50 |
| **并行函数调用（流式）** | 只发第一个，`index` 恒为 0 | 全部下发，`index` 跨 chunk 稳定递增 |
| **思考签名** | base64 拼进 `tool_call_id`（上千字符，易被前端截断） | 主要通过 OpenAI 扩展 `extra_content.google.thought_signature` 原样回传；进程内短期缓存、旧 id 格式与官方 `skip_thought_signature_validator` 哨兵仅作兼容兜底 |
| **Cookie 通道 + 函数调用** | 静默把 `role=tool` 折成 model，发出错乱历史 | 原生下发函数声明，按 `functionCall` / `functionResponse` 回放历史并保留 thought signature |
| **Cookie 通道输入图** | 不压缩、不支持 http(s) 图片、不解析正文内联图 | 与标准通道一致（压缩开关对三条通道都生效） |
| **`stop` 字段** | 只接受数组，传字符串 422 | 字符串/数组都接受 |
| **`logprobs` 字段** | 按 Gemini 语义当整数 | 兼容 OpenAI 的 `logprobs: bool` + `top_logprobs: int` |
| **Express 流式 usage** | 从不下发，客户端显示 0 | 支持 `stream_options.include_usage` |
| **控制台 Cookie 回显** | 明文返回完整 Cookie | 仅返回“已配置/字段数/总长度”，不返回任何值的前后缀；输入框留空＝保持原 Cookie 不变 |
| **登录** | 无限速、会话 token 为确定值 | 失败 3 次后指数退避；随机会话 token，可单独失效 |
| **状态文件** | 每次读设置都同步读盘、非原子写 | 内存优先 + 原子写 + 权限 0600 + 支持 `STATE_DIR` |
| **文本保真** | 所有消息的多空格/缩进被压平 | 仅在确实抽走内联图片时才压平 |
| **2.5 Flash-Lite 思考预算** | 下限按 0 处理 | 下限 512（`0` 仍表示关闭） |
| **生图比例白名单** | 所有生图模型共用同一套比例 | 按模型分别校验；Pro/Flash Image 与 Nano Banana 2.1 支持含 `9:21` 在内的 15 种比例，Flash-Lite Image 使用较小白名单 |

思考签名优先使用请求/响应中的 `extra_content.google` 携带，因此跨进程、多副本部署不依赖本地缓存；旧格式、进程内缓存与跳过校验哨兵仅用于兼容缺失显式签名的客户端。

---

## 控制台与模型参数

控制台"模型参数"面板可在线调整全局默认值，并按所选模型显示其支持情况。可调项：思考强度（3.x/4.x 与生图模型的档位）、生图分辨率与默认比例、采样默认值（temperature/top_p/max_tokens）、输入图压缩（开关/边长/质量）、重试次数与退避、假流式/轮询/安全分显示、预填充兼容模式与"预填充时压制原生思考"开关、续写指令模板、Cookie 调试日志，以及全局的可配置输入搬运。

### 参数优先级

**单次请求 > 该模型专属 > 控制台全局默认 > 内置默认。**

- 有请求级写法的参数：请求体字段优先。标准字段 `temperature`/`top_p`/`max_tokens` 等，扩展字段 `reasoning_effort`、`thinking_budget`、`image_size`、`aspect_ratio`/`ar`。客户端不传时依次回退到"该模型专属 → 控制台全局 → 模型默认"。
- 两个例外：
  1. **"模型不支持"优先级最高**（最后一步裁剪）：目标模型不支持的参数，无论来自请求、专属还是全局都会被移除（避免 400）。
  2. **全局项无请求级/专属写法**：图压缩、重试、假流式、轮询、安全分显示、预填充模式与压制开关、输入搬运、顶部注入、Cookie 调试仅由控制台全局决定（续写指令模板支持按模型覆盖）。

### 按模型单独保存参数（per-model overrides）

模型参数面板顶部选择模型后，可为**当前所选模型**保存思考、生图、采样、system/预填充注入、续写指令及思维链守卫等专属参数；以控制台「① 按模型参数」区为准。

- **保存为该模型专属**：保存「① 按模型参数」区字段；下拉框中该模型名后会显示 `★`，并出现“已有专属参数”徽章。
- **清除该模型专属**：删除该模型专属配置，回退到全局默认。
- 底部“保存全局设置”只保存「② 全局设置」区，不修改「① 按模型参数」区；要修改全局模型参数，请顶部选择“＊ 全局默认”并使用上方“保存为全局默认”。
- 基础设施项（图压缩/重试/假流式/预填充模式与压制/安全分/Cookie 调试）不支持按模型覆盖，始终全局唯一。

### 按模型能力自动裁剪（`app/model_capabilities.py`，依据官方文档）

- **采样参数弃用**：自 **Gemini 3.6 Flash / 3.5 Flash-Lite 起（及所有更新/未来模型）**，`temperature`/`top_p`/`top_k` 已废弃（现被忽略、未来返回 400），代理会**自动移除**；更早的 3.x（如 3.0–3.5 非 lite）仍可用，但官方建议保持默认。
- **`candidate_count`**：所有 Gemini 3.x 不支持，自动移除。
- **思考**：Gemini 3.x 用 `thinking_level`（`minimal`/`low`/`medium`/`high`，不可完全关闭；各模型默认不同，如 3.6-flash=medium、pro=high、flash-lite=minimal）；
  - **`gemini-3.7-flash`（2026-08 新增）**：官方默认档位 **`medium`**（取代旧 3.x 的 `high`），档位表只提供 **`low`/`medium`/`high`——没有 `minimal`**（出处：`intro_gemini_3_7_flash.ipynb`）。因此在 3.7 上选「关闭原生思考」会压到 `low`（就近合法档），而不是发一个不支持的枚举去冒 400 风险。同理，**3.7 及更新/未知型号一律不提供 `minimal`**，等真机验证后再逐个放开；`thinking_level` 与旧的 `thinking_budget` **不可同时出现**（官方明确会 400），本代理只会二选一。Gemini 2.5 已于 2026-10-16 停用，其 `thinking_budget` 专用分支已删除（2.5 名称按旧代模型处理，不下发思考配置）。
  - **`gemini-4-argon`（2026-10 新增）**：档位 `low`/`medium`/`high`，默认 `medium`，无 `minimal`；采样与惩罚参数自动剥离。单次请求输出上限 65536，`max_tokens` 超过时代理**夹到 65536**（官方长解码会返回 `finish_reason=CONTINUATION` 并要求带 `continuation_token` 续请求，本代理不做续传）。
  - **`gemini-4-carbon`（2026-11-11 新增）**：能力档案与计费同 4-argon 一类——档位 `low`/`medium`/`high`、默认 `medium`、无 `minimal`，采样与惩罚参数剥离，单次输出上限 65536（超长解码夹断）。官方首发价与 4-argon 相同（$2 / $10，缓存输入 95% 折扣），并同样在 **2026-12-01 起翻倍到 $4 / $20**，已写入 `MODEL_PRICING` / `PRICE_SCHEDULE` / `CACHED_INPUT_RATIO_OVERRIDES`；SA 额度保护按调价后价格预留（$4 / $20）。
  - **`gemini-4-hydrogen`（2026-11-12 新增计费）**：按 [Google Cloud 官方 SKU 目录](https://cloud.google.com/skus/?filter=hydrogen) 的 global 标准价计费：输入 **$1.50**、文本输出 **$7.50**、缓存输入 **$0.075**／百万 token（缓存按 5% 计费）；Flex 为 **$0.75 / $3.75 / $0.0375**，Priority 沿用现有 1.8 倍系数。未查到官方首发返还或定时调价规则，不套用 Carbon/Argon 的翻倍计划；SA 额度按标准 SKU 价及所选档位计算。已加入本地与兜底模型目录；按社区 Vertex 成功调用反馈加入模型 ID `gemini-4-hydrogen`，但官方模型文档尚未收录，开放范围未知，不能保证所有项目或 Express/Cookie 通道可用；本次未做真实模型调用。
  - **`gemini-4-neon`（2026-11-19 新增计费）**：按 [Google Cloud 官方定价](https://cloud.google.com/model-garden/pricing)，Global 每百万 token 的输入／输出（含思考）／缓存读分别为：标准 **$3.00 / $15.00 / $0.15**，Priority **$5.40 / $27.00 / $0.27**，Flex **$1.50 / $7.50 / $0.075**。费用以 Global 价目为基准估算；非 Global 端点按官方 +10% 计（花费统计与 SA 额度保护一致）。不套用 Carbon/Argon 的促销或调价；不新增显式缓存写入计费、模型目录项或路由。[官方模型页](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-neon)注明仅在部分区域向已验证企业客户开放；本次未调用上游。
  - **原生思考控制（`native_thinking_mode`）**——控制台"思考强度"卡片的下拉，支持"保存为该模型专属"：
    - **跟随请求（默认）**：用前端发来的 `reasoning_effort`。⚠️ SillyTavern 等前端常在**每次请求都发 `reasoning_effort`（如 `xhigh`）**，会覆盖你在控制台设的档位。
    - **关闭原生思考（角色扮演推荐）**：忽略前端 effort，把档位压到该模型最低合法档（3.x=`minimal`、Pro/3.7+/4.x=`low`、生图=`minimal`；3-pro-image 不可调），并**不返回思考**。
    - **强制用上方档位**：忽略前端 effort，用你在卡片里选的档位（返回思考）。
  - 🎭 **酒馆预设“卡原生思维链”一键配置**：许多预设把思维链写在 **system 提示**里（不是预填充），并恒发 `reasoning_effort=xhigh`。把"原生思考控制"选 **“关闭原生思考”** 即可（可用"保存为该模型专属"只对 3.6-flash 生效），让预设自己的思维链接管。
  - ⚠️ **重要（Studio/Cookie 通道实测）**：`batchGraphql` 私有接口**会忽略 `includeThoughts=false`**——即使设了也照样回传思考。因此 Cookie 通道在"关闭原生思考"时会**在响应侧主动剥离思考块**，并**把档位压到 `minimal`**（这才是真正减少原生思考、避免重预设在思考阶段被截断/无正文的关键）。标准（Express）通道由 SDK 原生支持不返回思考。
  - 🩺 **3.6-flash 在 Studio 只返回思考、无正文（`FINISH_REASON_UNSPECIFIED`）怎么办**：真机定案——这是**原生思考在 HIGH 档跑飞/被截断**（SillyTavern 恒发 `reasoning_effort=xhigh` 覆盖了控制台档位），**不是**安全策略/`HARM_CATEGORY_JAILBREAK` 的问题（已用含/不含 jailbreak 的多组对照验证）。**解决：把"原生思考控制"设为"关闭原生思考"**（对 3.6-flash 用"保存为该模型专属"），即忽略前端 `xhigh`、压到 `minimal` 并剥离原生思考——真机验证可稳定输出正文与预设自带的思维链。仅设"思考档位=minimal"无效，因为会被前端 `xhigh` 覆盖。
- **生图**：剥离全部采样参数；`response_modalities=["TEXT","IMAGE"]`；名字含 `image` 或 `nano-banana` 都识别为生图模型。**思考档位**：三通道对 3.1-flash-image（合法档 `minimal`/`high`）与 nano-banana-2.1（`minimal`/`medium`/`high`）下发 `thinking_level`，默认 `high`，可在控制台按模型调整；3-pro-image 不下发（真机带该参数返回 400，其唯一档位 `high` 即模型默认）。**比例白名单**：pro-image、flash-image、nano-banana-2.1 均为 15 种（含 `1:4/4:1/1:8/8:1/9:21`），flash-lite-image 10 种。**Nano Banana 专属**：追加 4 个 `HARM_CATEGORY_IMAGE_*` 安全分类（阈值 OFF）并设 `media_resolution=HIGH`（提升输入图理解精度，非输出尺寸）。控制台按所选模型过滤比例，后端也会校验，选到不支持的比例会**自动回退为"由模型决定"（不报错）**。
- **预填充（重要，专为 SillyTavern 等酒馆预设优化）**：Gemini 3.x 拒绝以 `model` 轮次结尾的请求（返回 `Requests ending with a model turn are not supported.`）。代理内置"预填充智能兼容"（`smart`/`minimal`/`off`，默认 `smart`，控制台可切）：
  - **按模型能力自动选策略**：2.5 及更早模型允许以 model 轮次结尾 → **原生透传**，模型直接续写你的预填充，最忠实；3.x 拒绝 → 自动把末尾 assistant 预填充转成末尾 user 的“续写指令”（模板可在控制台自定义）。两种情况都会把预填充文本**拼回输出开头**，并对模型复述的重叠部分**自动去重**。
  - **真流式故障转移**：Express/SA 的本地预填充前缀延迟到有效上游输出或正常终止时发送，且仅发送一次。`hybrid` 下，Express 尚未输出有效内容就遇到 429/503，内部重试耗尽后仍可切换到下一个已启用通道（如 Vertex SA），不会因预填充提前下发而阻止切换或重复前缀；已输出有效上游内容后不再重试或切换。
  - **3.x 轮次出口兜底**：即使不是普通 assistant 纯文本预填充（例如末尾悬空 `tool_calls`、仅 `reasoning_content`、仅思考签名，或前端直接发送 `role=model`），转换后仍以 model 轮结尾也会触发同一个 400。代理在 Express/SA 共用的 `create_gemini_prompt` 与 Cookie 独立转换出口检查**转换结果**，对要求 user 收尾的 3.x 自动补一句极短 user 推动语；2.5 及更早保持原生 model 结尾透传。触发时日志为 `🩹 [轮次兜底]`，开启出站调试还会显示请求末条 role。
  - **预填充时压制原生思考（"卡思维链"，默认开启）**：酒馆预设通常自带思维链，靠预填充卡掉模型原生思考、让预设的思维链接管。开启后，检测到预填充即把思考压到该模型最低并**不回传思考**：3.x 压到 `minimal`（`pro` 无 minimal 则 `low`，官方规定 3.x 无法完全关闭思考）。**单次请求显式传 `reasoning_effort` / `thinking_budget` 时不压制**（请求优先）。可在控制台关闭此开关恢复模型原生思考。
  - **与模型名无关，新模型自动生效**。
- **可选输入处理**：控制台可配置输入搬运与顶部注入。顶部注入只将所选持久化方案的正文原样置于请求 `messages` 首位，开启后所有路由均注入（勾选「仅对 fake- 请求注入」时只改写 `fake-` 前缀请求）；只有随机抽取按实际 Express/Cookie 路由限定时，SA 使用固定方案；它不读取或改写 user 输入，也不解析宏，和输入搬运独立。两项默认关闭，未完成各自所需配置时不改变请求。
- **新增/未来模型**：按家族/版本模式自动归类；未知/未来型号按"最新代"前向安全处理（自动移除已废弃采样参数、走预填充兼容）。

---

## 标准模式的 location（能指定，且能修好"偶发 404 / 随机区域"）

**实测结论（2026-08-14，真机验证）**：留空时 location 由 Google 后端自选，**可能落到该模型不提供服务的区域直接 404**；显式钉定后同一个 Key、同一个模型即正常。

| 请求形态 | `gemini-2.5-pro` | 说明 |
|---|---|---|
| 裸模型名（旧行为）→ express 端点 `https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent` | **404** `projects/…/locations/asia-southeast1/…was not found` | 区域由后端路由，落到没有该模型的区域 |
| `projects/{project}/locations/global/publishers/google/models/{model}` | **200 正常出文** | 区域由我们钉定 ✅ |

**默认已经是 `global`**（多数 Gemini 模型只在 global 提供）。控制台「模型参数 → ② 全局设置 → 标准模式 location」下拉里除 `global` 外还列出了 Agent Platform 提供 Gemini 的各区域（美国 / 欧洲 / 亚太 / 其它，共 30 项）可按需切换；选「默认（后端自选）」＝回到旧行为。

**项目 ID 不需要单独配**：自动用「通道与凭证」页填的那个（或环境变量 `GOOGLE_PROJECT_ID`）——一个人通常只有一个 Express 项目。两者都没有时自动退回裸模型名（不会拼出半截路径）。

**钉定失败会自动兜底**：若钉定路径返回"模型不存在 / 需要计费"，代理会**自动退回裸模型名重试一次**（＝旧行为）并在日志说明怎么修。实机验证：故意把 Project ID 换成一个未开计费的项目，非流式与流式都仍能正常出文。所以把默认值设成 `global` 不会让任何既有配置变糟。

几个必须知道的边界（都是实测）：

- **项目必须是该 API Key 有权、且已开启计费的项目**。换成别的项目会 `403 requires billing to be enabled`。
- **区域端点主机不通**：`https://{location}-aiplatform.googleapis.com/...` 配 Express Key 会 404（该模型在那个区域没有）。因此钉定走的是**全局主机 + 路径里带 location**，不是换主机。
- **有的模型只在 `global` 提供**（如 `gemini-2.5-pro`），所以推荐 `global`。
- SDK 层面**不能**给 `Client` 传 `location`：`api_key` 与 `project/location` 互斥，硬传会 `ValueError`。钉定是靠**模型资源路径**实现的（`google-genai` 的 `t_model()` 对 `projects/` 开头的 model 原样透传）。
- 启动后第一次调用会打印一行端点解析结果，便于核对；钉定生效时另有一行 `🌐 [上游端点] 已钉定 location: projects/...`。

> 📌 **勘误**：本文件上一版写的"Express 模式无法指定 location、报错里的区域无从干预"**是错的**——那个结论只验证了"不能给 Client 传 location"，漏了"可以用完整资源路径钉定"这条路。已按真机结果更正。

---

## Studio(Cookie) 通道：免登录 与 非 Express 项目

两种设想都做了真机验证（2026-08-14）：

| 场景 | 结果 |
|---|---|
| **不带 Cookie（免登录）** + Express 项目 | ❌ `Permission 'aiplatform.endpoints.predict' denied` |
| **不带 Cookie（免登录）** + 非 Express 项目 | ❌ `requires billing to be enabled` |
| 不带 Cookie + 空项目 | ❌ `Request contains an invalid argument` |
| 带 Cookie + Express 项目 | ✅ 正常出文 |
| 带 Cookie + 非 Express 项目（未开计费） | ❌ `requires billing to be enabled` |

结论与代码现状：

- **本通道用的 `batchGraphql` 控制台接口不接受匿名调用**，必须有登录态（SAPISIDHASH）。浏览器里"不登录也能用 Studio"走的是**另一条**面向未登录用户的接口/额度，本项目当前不支持。若你能抓到那条请求（F12 → Network → 复制 URL、请求头与 payload），加一条上游并不难。
- **代理里并没有"检测是不是 Express 项目就拒绝"的逻辑**——能不能用只取决于：① 有登录态 Cookie；② Project ID 填的项目**该账号有权限且已开启计费**。是否 Express 项目本身不是门槛。
- 但旧版有个**误导人的 bug**：`Permission ... denied on resource //…/projects/xxx` 这类**项目级**错误会命中"Cookie 过期"关键词，于是提示你反复重取 Cookie，怎么弄都好不了。现在已按错误内容分流：点名了具体项目/计费的错误会给**项目层面**的排查指引（检查 Project ID / 开启计费 / 账号权限），只有纯会话失效才提示重取 Cookie。

---

## Cookie(Studio) 通道的原生函数调用

Cookie 直连通道会把 OpenAI `tools` 转成 batchGraphql 的原生 `functionDeclarations`。`tool_choice=none` 会直接省略全部上游工具；`auto` / `required` / 指定自定义函数分别使用 Studio 的 `AUTO` / `ANY` 模式。嵌套对象与数组参数会递归转换成 Studio 私有 UI Schema。内建 `googleSearch` 没有可放进 `allowedFunctionNames` 的声明名，因此搜索请求不附加自定义函数的 `toolConfig`。

| 情况 | 行为 |
|---|---|
| 自定义函数声明 | 原生下发；流式与非流式响应都返回 OpenAI `tool_calls` |
| 声明里含搜索类工具（`google_search` / `web_search` 等） | 映射为 Studio 内建 `googleSearch`。实机确认 batchGraphql 不允许它与自定义函数混用：混合 AUTO/required 请求优先自定义函数并忽略搜索；显式强制搜索时只发送 `googleSearch` |
| 历史里的 assistant `tool_calls` | 回放为 role=`model` 的 `functionCall` Parts，并从 `extra_content` 或短期缓存恢复 thought signature |
| 连续的 role=`tool` 结果 | 按 `tool_call_id` 关联函数名，合并为 role=`user` 的 `functionResponse` Parts；并行顺序为 FC1, FC2, FR1, FR2 |
| 模型或协议明确拒绝原生函数 Schema | 仅本次固定降级为文本工具观测并重试一次；没有用户可见策略开关，也不会恢复旧版严格拒绝路径 |

---

## 思维链守卫（`prefill_cot_guard`，默认开）

针对「**预填充确实卡掉了原生思维链，但预设自己的思维链也经常不写、直接出正文**」：

- **成因**：预填充只是把话头停在你预设自己的**未闭合思维链开标签**上，请求里**没有任何一句话**告诉模型"接下来必须先完成思考再写正文"。模型于是常常跨过思考直接写正文，输出里只剩一个孤立开标签，前端正则自然抓不到思维链。
- **做法**：自动识别预填充里未闭合的标签名（**不预设任何具体标签**，只按"开了没闭合"这一形状匹配，`<thinking>`、`<CoT>`、`<plan_1>`、`<分析~>` 之类自定义标签都能识别），在续写指令**末尾**（即模型最后读到的位置）追加一条硬性要求：先逐条写完该标签内的思考 → 用对应闭合标签收尾 → 然后才写正文，且不允许空标签。`smart` 与 `keep_turn` 两种模式都生效。
- **无副作用**：预填充里没有未闭合标签时（普通句子），本项什么都不做；生图模型不适用；可按模型单独开关。
- **仍不稳定时的对照实验**：把「原生思考控制」从 **关闭原生思考** 改成 **强制用上方档位 + `low`** 再测一轮。把档位压到 `minimal` 会把模型推向"直接给答案"的行为，**有可能连带跳过预设要求的长思维链**；`low` 保留一点推理惯性、同时仍显著少于默认档。这一条是机理推断，请以你自己的 A/B 结果为准。

---

## Cookie 直连模式配置指引（支持手机与电脑）

> ⚠️ **使用前请先读这段风险提示**
>
> Cookie 直连模式的原理是：用硬编码的网页客户端 key 和固定的 `querySignature`，
> 冒充 Google Cloud 控制台前端去调用其**私有** `batchGraphql` 接口。因此：
>
> - **无兼容性承诺**：这是内部接口，Google 改一次 `querySignature` 或参数结构就会全线失效，且不会有任何公告。
> - **条款风险**：以自动化方式访问非公开接口，可能与 Google Cloud 的使用条款相冲突，存在账号被限制或处置的风险。请仅用自有账号、自担风险。
> - **凭证敏感度极高**：配置的 Cookie 含 `__Secure-1PSID` 等完整会话凭证，等价于该 Google 账号的完整访问权。请勿把本服务部署到公开可访问的地方，务必设置强 `API_KEY`。
>
> 如果需要官方接口与更稳定的兼容性，请使用 Express API Key 或服务账号（Vertex SA）通道。

在控制台切换到 **Agent Platform Studio (Cookie 直连反代)**，需配置 **Cookie** 与 **Project ID**：

### 1. 获取完整 Google Cookie
关键会话凭证（如 `__Secure-1PSIDTS`、`__Secure-1PSID`）带 `HttpOnly`，无法用书签脚本提取，需按下述方式获取：
- **电脑端**：登录 [Google Cloud Console](https://console.cloud.google.com) → 按 **F12** → **Network** → 刷新页面 → 点任意成功请求 → 复制 **Request Headers** 里的 `Cookie:` 整段，粘贴到控制台。
- **手机端**：iOS(Safari) 或 Android(Kiwi) 安装 `Cookie-Editor` → 登录控制台 → 插件 **Export** 为 **Header String** 或 **JSON** → 整段粘贴，系统自动解析。

### 2. 获取 Project ID
- 从控制台顶部项目选择器复制，或直接把含 `?project=xxx` 的整条 URL 粘贴到输入框，系统自动提取。

> ⚠️ **关于 Cookie 有效期**：通常较为持久——只要不退出登录、不修改密码、Google 未主动失效会话，一般可维持**数周甚至更久**（实测可用一个月以上），**并非只有 1~2 小时**。仅当接口确实报 `Permission Denied` / `predict denied` 时，重新获取并到控制台保存激活即可。

---

## 调用示例

### 查询模型

```bash
curl http://localhost:8050/v1/models \
  -H "Authorization: Bearer your_adapter_api_key"
```

### 非流式对话

```bash
curl http://localhost:8050/v1/chat/completions \
  -H "Authorization: Bearer your_adapter_api_key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-2.5-flash",
    "messages": [
      {"role": "user", "content": "用一句话介绍 Gemini。"}
    ],
    "stream": false
  }'
```

### 流式对话

```bash
curl http://localhost:8050/v1/chat/completions \
  -H "Authorization: Bearer your_adapter_api_key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-2.5-flash",
    "messages": [
      {"role": "user", "content": "写一首短诗。"}
    ],
    "stream": true
  }'
```

### Google Search 搜索增强（文本模型）

在模型名后加 `-search` 后缀：

```json
{
  "model": "gemini-2.5-flash-search",
  "messages": [
    {"role": "user", "content": "今天有哪些 Gemini API 相关更新？"}
  ]
}
```

### 单次请求覆盖参数（任意前端可用）

通过请求体额外字段按需覆盖控制台默认：

```json
{
  "model": "gemini-3-pro-image",
  "messages": [{"role": "user", "content": "生成一只赛博朋克猫"}],
  "image_size": "2K",
  "aspect_ratio": "16:9"
}
```

（文本模型可用 `reasoning_effort`：`low`/`medium`/`high`。）

> **注**：`temperature`/`top_p`/`max_tokens` 等标准字段、以及上述扩展字段，其优先级恒高于"该模型专属"与"控制台全局"设置。若要为某模型设持久默认值又不想每次请求都带，请用控制台的"保存为该模型专属"。

---

## 模型列表配置

> ⚠️ **行为变更（2026-08 起）**：模型列表**不再自动从远程拉取**（曾于启动时与 `/v1/models` 每 3600s 自动刷新）。加载顺序为 **内存缓存 → 磁盘缓存 `STATE_DIR/models.json` → 本地 `vertexModels.json` → 空**。
>
> - **升级后首次使用**：在控制台「选择模型」区点 **🌐 获取远程模型**（拉取远程配置并持久化到磁盘），或点 **📝 编辑模型** 手动添加自定义模型。
> - **自定义模型**持久化在 `web_state.json`，重建容器不丢，会合并进 `/v1/models` 与模型下拉（`fake-` / `-search` 变体自动生成）。
> - 远程地址仍为 `https://raw.githubusercontent.com/bad-woman/vertex2openai/main/vertexModels.json`（可设环境变量 `MODELS_CONFIG_URL` 覆盖）；**只有手动点击「获取远程模型」时才会访问远程**。

默认模型列表（本地 `vertexModels.json` 或远程配置）：

```json
{
  "models": [
    "gemini-4-hydrogen",
    "gemini-4-carbon",
    "gemini-4-argon",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash-image",
    "gemini-nano-banana-2.1",
    "gemini-3-pro-image",
    "gemini-3-flash-preview"
  ]
}
```

> ⏰ **停用时间线（核对于 2026-07-26，请自行复核官方 deprecations 页）**
> - `gemini-2.5-pro` / `gemini-2.5-flash` / `gemini-2.5-flash-lite`：**2026-10-16 停用**，已从默认清单移除，`thinking_budget` 专用分支与控制台 2.5 预算输入已删除（2026-10-14 同步上游）。
> - `gemini-nano-banana-2.1`：GA 于 2026-10-06，**仅 `global`**，仅支持 Standard PayGo。
> - `gemini-3-flash-preview`：官方推荐替代为 `gemini-3.5-flash`，但**该模型目前仍可正常调用**（2026-07-26 用 Express Key 实机验证通过），因此**保留在默认清单中**；待官方正式停用后再移除。
> - `gemini-3.1-flash-image` / `gemini-3-pro-image`：GA 版本（不带 `-preview`），对应的 `-preview` 版本已于 2026-06-25 停用。

`/v1/models` 会自动为**非生图**的 Gemini 模型生成带 `-search` 后缀的别名。新增模型在控制台「📝 编辑模型」添加即可（能力自动归类，无需改代码）。

---

## 用量与花费统计

### 客户端标准 usage

非流式响应始终包含 `usage`。流式请求需显式开启：

```json
{
  "model": "gemini-3.6-flash",
  "messages": [{"role": "user", "content": "你好"}],
  "stream": true,
  "stream_options": {"include_usage": true}
}
```

Express / 服务账号的真流式、`fake-` 假流式，以及 Cookie 真流式/生图假流式，均在正常收尾时按 **内容 → finish_reason → usage 尾块 → `[DONE]`** 输出。用量尾块的 `choices` 为 `[]`，全请求只发送一次（多候选亦然）；其余普通数据块的 `usage` 为 `null`。不传 `include_usage` 或设为 `false` 时不发送用量尾块。连接中断、错误或取消时不保证收到尾块，不能把缺少尾块理解为零消耗。

Express / 服务账号的 `fake-` 假流式在上游失败收尾时（错误事件之后、`[DONE]` 之前）同样补发用量尾块：已拿到上游响应则为真实用量，否则全为 0；hybrid 包装层自己生成的错误收尾补全零尾块。这样 GPROXY 等按「响应字节 ÷ 2」估算缺失用量的下游网关，不会把失败请求估成大额输出。假流式等待与退避期间的心跳为空 `content` 数据块（`delta: {"content": ""}`），让客户端持续收到数据、计时不停；这些心跳每块约 239 字节，会计入按字节估算用量的下游网关。

Express / 服务账号的 `fake-` 假流式会输出生命周期诊断日志，方便排查长时间等待：开始时记录应用层最多尝试次数、退避秒数、PayGo 请求头档位与传输超时配置（取不到的写「未知」）；每次应用层尝试记录第几次（不等于 SDK 内部 HTTP 请求次数）；等待上游完整响应期间每约 30 秒记录一次本轮与累计耗时，单次尝试等满 60 秒记一次慢请求 WARN（仅观测，不终止请求）；上游返回时立即记录耗时、finish_reason 与 usage（无 usage 记为未知）；失败、退避和通道切换记录异常类型与脱敏摘要。每个请求只有一条结束记录：成功要等全部 SSE 发出后才记，并分开给出等待上游、转换、下游发送耗时；取消记录所处阶段、上游任务是否已完成、是否已请求取消，文案为「连接断开或任务取消」，不判断是谁断开。心跳只是保活，不代表模型在生成。这些日志不改变超时、重试、故障转移、心跳及 SSE 输出；客户端断开或生成器提前关闭时，仍在等待的上游任务会被取消，不再遗留后台调用。

三通道统一映射为以下字段（示例数值）：

```json
{
  "prompt_tokens": 100,
  "completion_tokens": 50,
  "total_tokens": 150,
  "prompt_tokens_details": {"cached_tokens": 40},
  "completion_tokens_details": {"reasoning_tokens": 30}
}
```

- `prompt_tokens` 已包含缓存命中令牌；`cached_tokens` 是其中的子集，不重复相加。
- `completion_tokens` = Gemini 的候选输出令牌 + 思考令牌；`reasoning_tokens` 是其中的思考部分，不再额外叠加。是否显示思考正文不影响实际消耗映射。
- `total_tokens` 优先保留上游真实值，缺失时回退为输入 + 输出。上游总数还可能包含工具使用提示令牌，因此不强行用“总数减输入”猜测输出。
- 缺失/空值按零处理，**不根据正文长度估算**。Cookie 私有接口通常不回传用量，此时返回零；有数据时正常映射，但仍不计入控制台 token/花费大盘。
- SDK 的用量累计和费用估算同步使用包含思考的输出数；不追溯改写历史统计。

### 控制台统计

- **Token 用量**：标准 Express / 服务账号通道请求后由上游回传的 `usageMetadata` 累计（Cookie 私有接口通常不回传，不计入）。持久化在 `STATE_DIR/stats.json`，重建容器不丢；首页展示累计数字、**按实际输入/输出比例动态更新的 Token 条**，以及最近 7/30 天每日趋势。趋势图无论实际只积累了几天数据，都会补齐完整日期窗口，避免单日数据拉成整块柱；每一天以 **Prompt（蓝）/ Completion（橙）** 堆叠柱呈现，鼠标悬停或键盘聚焦可查看 token 与请求明细。
- **缓存命中率**：`usageMetadata.cachedContentTokenCount` 报告命中上下文缓存的输入 token。**服务账号（标准 Vertex）通道默认开启隐式缓存（90% 折扣）**，命中率 = 缓存命中 / 输入 token——命中率越高越省钱。
- **估算美刀花费**：按官方 [Agent Platform 按量价](https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing)（`app/model_pricing.py`）估算：未命中输入全价 + **命中输入 10%**（90% 折扣；Gemini 4 系 `gemini-4-argon` / `carbon` / `hydrogen` / `neon` 官方为 95% 折扣，按 5% 计）+ 输出全价。**按 PayGo 档位计费**：Standard ×1（基准） / **Priority ×1.8** / **Flex ×0.5**（半价），由控制台 `paygo_tier` 设置决定（`auto` = Priority，但生图模型在 `auto` 下按 Standard；2.x 模型不支持 flex 会自动降级 standard）。统计按**本次实际生效档位**计：优先采用上游明确返回的 `service_tier`（standard/priority/flex）；未给出时 `traffic_type=ON_DEMAND` 视为 standard；仍无法判断时才按请求档位估算。非 global 的 auto/flex/priority 会降级为 Standard（不发 PayGo 层级头），不会按未生效档位多算或少算；这里指估算与实际发送档位，不等于把控制台切到 standard 模式或强制绕过预配吞吐。未知/未来模型不计费（避免误报）；生图模型图片输出按张计费、token 统计无法覆盖，仅文本部分计入。**区域按本次请求实际位置计**：非 global 端点（含 `us` / `eu` 多区域与具体区域）单价 +10%（官方规则），SA 额度保护与花费统计一致；Express 裸模型名（后端自选区域）无法确认位置，按 global 基准计，SA 裸模型名按本次实际区域计（账号配置区域、区域回退或 24 小时固定区域实际使用的 us/eu）。价格为 2026-08 核实值（`gemini-4-argon`、`gemini-3.8-flash` 于 2026-10-14 补核，`gemini-4-carbon` 于 2026-11-11 新增），官方调价后请更新 `MODEL_PRICING`；已公布的定时调价写在 `PRICE_SCHEDULE`，按服务器本地日期（日志时区，默认 Asia/Shanghai）自动切换：4-argon / 4-carbon 2026-12-01 起 $4 / $20，3.8/3.7/3.6-flash 2027-01-01 起 $1.5 / $7.5。
- **服务健康度**：圆环只表达互斥的**成功 / 错误**结果，中心显示已完成请求的成功率；“拥堵重试”是一次额外尝试、不属于请求最终结果，单列为独立指标，避免三者相加大于总请求时产生错误的部分-整体图示。

---

## 三通道策略与混合自动（Express API Key / Cookie 直连 / 服务账号）

控制台「通道与凭证」页以**四个标签页**切换与管理，`web_state.json` 中旧版 `use_web_proxy` 布尔开关会自动迁移：

| 标签页 / 策略 | 行为 |
|---|---|
| `express`（默认） | 只走 Express API Key 标准通道 |
| `cookie` | 只走 Cookie 直连反代（走网页端配额，规避 429） |
| `vertex` | 只走服务账号（标准 Vertex AI 认证） |
| `hybrid`（推荐） | 按「混合自动」页配置的顺序尝试，限流/5xx/未出流失败自动切换下一通道 |

**混合自动可配置（「混合自动」标签页）**：
- **参与通道开关**：3 个通道各自勾选是否参与（至少要勾一个）。
- **调度方式**：`priority` 按配置顺序尝试（默认，保持旧行为）；`random` 每次新请求都对已勾选通道做等概率随机排列，再按该排列故障转移。要启用三渠道随机，勾选 Express、Cookie、服务账号三个通道。随机是概率意义上的负载均衡，不承诺严格轮流；熔断中的通道仍会被跳过。
- **参与通道顺序**：固定优先级模式下用 ↑↓ 调整顺序；随机模式下该顺序仅作为参与列表，不决定首选通道。
- **优先级顺序**：↑↓ 调整尝试顺序（越靠上越先尝试）。
- **每通道独立重试次数**：各通道可单独设"失败后的内部重试上限"（留空 = 用全局 `retry_max`）——例如 Express 只重试 2 次就切走、Cookie 可重试 8 次扛限流。
- **PayGo 流量等级**：`auto / off / standard / flex / priority` + `paygo_only` 开关（作用于 Express 与服务账号两通道，见下方「PayGo 流量等级」）。

**故障转移规则**：
- 没有显式失败类别的旧错误，仍仅对 429 / 500 / 502 / 503 / 504（限流、上游繁忙）切换通道；400 / 401 / 403（配置、鉴权、权限问题）如实报错不切换。带明确类别的生成错误优先按类别处理：账号受限或停用（`PUP_LIMITED_DISABLED`）及生成协议错误即使返回 HTTP 502，也不重试或跨通道切换。
- **Cookie 权限错误**：HTTP 401/403 不保证跨通道重试；先区分项目权限、计费与会话失效，再按日志修复。
- **流式响应**：只有「尚未向客户端发出任何内容」时才会切换（SSE 心跳不计入）。一旦正文开始输出，错误只能如实收尾——SSE 流中途无法切换上游。生成协议失败会发送一个 OpenAI 错误事件，再发送一个 `[DONE]`，不补成功结束块、不重发前文。
- **生成结束语义**：`STOP` 为 `stop`（存在真实工具调用时为 `tool_calls`）；`MAX_TOKENS` 始终为 `length`；安全与合规过滤（含 `ESCALATION`）为 `content_filter`。工具调用不能覆盖过滤、截断或失败，防截断合成工具不计入真实调用。中间块可缺少结束原因，但最终缺少有效终止状态或返回未知结束值时会明确报告协议错误。
- **熔断保护**：任一通道连续失败 `failover_threshold` 次（默认 3）后冷却 `failover_cooldown_seconds` 秒（默认 60），冷却期间请求自动走另一条通道，避免限流风暴反复撞墙；成功后立即恢复。熔断按通道独立计数。
- 通道未配置凭证（无 Express Key / 无 Cookie / 无服务账号）会被路由层自动剔除，不会进入失败重试循环。

### 多账号凭证管理（Express Key 列表 / 多 Cookie 账号 / 多服务账号）

控制台「通道与凭证」页可在线管理（持久化在挂载卷 `web_state.json`，重建容器不丢）：

- **Express Key 列表**：多行文本框整表覆盖（每行一个 Key），可一键清除回落环境变量；只回显掩码（前后 4 位 + 长度），保存后 `refresh_keys()` 热生效。
- **Cookie 账号**：每行 = 一份 Cookie + 一个 Project ID，支持添加/更新/删除；新增时校验 SAPISID 族字段；Cookie 输入框留空 = 保持该账号原值。多账号时按「多 Key 轮询」开关轮询或随机选号；单账号行为与原来完全一致。
- **服务账号**：每行 = 一份 SA JSON（+ 可选 Project ID 覆盖 + 区域，区域默认 `global`），支持添加/更新/删除；新增时校验 JSON 结构与必需字段。只回显 `client_email` + project + location 掩码，SA JSON 永不回填（输入框留空 = 保持原值）。
- **同一请求恒用同一账号**：重试、流式、故障转移重发都不会串号（凭证取自请求级快照）。
- **凭证永不回显明文**：前端只显示掩码，完整 Cookie / Key / SA JSON 不会进入浏览器缓存或截图。
- **渠道探活**：同一页面顶部的独立卡片，一键逐条检查凭证是否仍然可用（两级判定：本地结构校验 + 真实最小请求）。详见上文「功能特性 → 渠道探活」。

---

## 服务账号（Vertex SA）通道配置指引

**认证原理**：`google-genai` SDK + `google-auth` 内部完成标准 OAuth2 JWT-bearer 授权——用服务账号私钥签 RS256 断言 JWT → `oauth2.googleapis.com/token` 换 `access_token`（约 1 小时）→ 请求带 `Authorization: Bearer`，过期自动刷新。**无需手写认证代码。**

**准备步骤**：
1. 在 Google Cloud 控制台创建服务账号（或直接用现有账号），授予该项目 `roles/aiplatform.user` 角色，并确保项目**已开启计费**（否则报 `403 requires billing to be enabled`）。
2. 为该服务账号创建 **Key（JSON）** 并下载（安全提示：服务账号 Key 是长期静态凭证，泄漏等于该账号全部权限，请妥善保管、只用于本项目、必要时轮换）。
3. 在控制台「通道与凭证 → 服务账号」标签页粘贴整段 SA JSON（`client_email` / `private_key` / `project_id` 三个字段必须有），选区域（默认 `global`），保存。或设置环境变量 `VERTEX_SA_FILE` 指向 key 文件路径（docker 挂载场景）。

**区域与 global 429**：`us` / `eu` 是 Google 多区域节点，SDK 自动使用 `aiplatform.us.rep.googleapis.com` / `eu`，可在 global 拥堵时分流；自动回退适用于 **Gemini 4 全系**（含 Neon / cyber 变体），某个区域是否真正开放由上游决定；可重试的区域上游失败会回到原始 global 错误，403 与本地预算错误保留自身归因。非 global 单价 **+10%**（额度与花费统计均已计入）。尚未换区且仍有重试次数时，当前 global 凭证遇到上游 **429**，会用**同一凭证**改发 us/eu：控制台 `sa_region_fallback_attempts` 可设 **1**（随机一个区域，默认）或 **2**（最多 us/eu 都试、顺序随机）；每次**实际发出的区域请求**占用一次通道剩余重试（客户端构造失败、尚未发请求时会在同一重试槽继续尝试另一个候选区）：剩 0 次不换区；剩 1 次仍可发一个区域请求；剩至少 2 次且首区请求发生可重试错误（如临时 404）时才继续第二个；首区成功、403 或本地预算错误都不会继续第二个。不写回账号配置；区域尝试本身不计凭证熔断，但触发换区的原始 global 429 会按原规则计入一次候选熔断；本地额度错误与 502/503 不触发换区，之后仍按原逻辑轮换凭证。任一区域调用成功后会把这枚凭证**固定在该区域 24 小时**（`STATE_DIR/sa_region_pins.sqlite3`，从固定时刻起算、不滑动续期），期间该凭证被选中后的 Gemini 4 裸模型请求直接走该区域并按非 global 计费（固定记录不改变账号轮询/亲和选号）；固定期内不再自动换区，固定区域若持续 429 仍按原有重试/凭证轮换处理，24 小时内不会自动改回 global 或另一个区域。区域回退占用通道重试：SA 通道实际生效的重试次数（控制台通道覆盖优先于全局 `retry_max`）为 0 时不触发，每次实际区域请求各占一次；区域尝试都失败且没有其它凭证时停止该通道内部重试；只有可重试的区域失败（429/502/503，或自动换区后的临时 us/eu 端点 404）才用原始 global 错误收尾，此时 hybrid 仍可切到下一通道；区域 403 保留自身归因且不会触发切换；本地预算错误也保留自身归因，但 `BudgetUnavailable` 仍按既有可重试规则参与重试与 hybrid 切换。手动把账号设为 us/eu 时遇到 404 不享受这个特判，也不会自动换区。账号或请求显式钉定完整资源路径（`projects/.../locations/...`）时，按路径中的 location 计费并禁用自动换区与区域固定，避免主机与路径区域不一致；此类请求也不自动轮换凭证（换号可能落到不同项目/权限），区域段含空白或非法字符时直接返回 400。完整资源路径只钉定请求目标，不会按路径里的 `project` 选择凭证：SA 仍先按轮询/亲和选号，若该凭证无此项目权限会返回 403，不会自动改用同项目的另一份凭证；费用仍记在所选凭证的本地账本。控制台探活对 us/eu 账号仅在所选裸模型不是 Gemini 4 时改用 `gemini-4-hydrogen`（Gemini 4 全系按所选模型探测；完整资源路径按路径区域/模型探测）；探活通过只说明该区域/模型可调通，不代表账号配置区域的业务模型可用。设置了 `VERTEX_BASE_URL` 的自定义端点部署中 SDK 固定使用该主机，自动换区与区域固定都被禁用，手动选 us/eu 也取决于该端点是否支持。Express 通道的 `express_location` 不提供 us/eu（其客户端固定走 global 主机，多区域需要单独改造）。

**旧配置兼容**：带 `[PAY]` 前缀的模型名（旧版服务账号模式的入口）在 `vertex` / `hybrid` 策略下会被自动剥掉前缀走服务账号通道。**注意（hybrid 顺序相关）**：`[PAY]` 前缀是在服务账号（vertex）通道内被剥除的；混合自动下若把 Express 排在 vertex 之前，请求会先打到 Express——Express 不认 `[PAY]`，会按"该前缀仅在服务账号通道剥除"返回 400 且不切换（400 属不可切换错误）。需要用 `[PAY]` 时请把策略设为 `vertex`，或在「混合自动」里把服务账号通道排到 Express 之前。

**常见错误**：
- `403 Permission 'aiplatform.endpoints.predict' denied` → 服务账号缺角色或项目没开计费（见上）。
- `401 Unauthorized` / token 类错误 → SA Key 无效或已删除，重新生成。

---

## raw 纯净入口（只做协议转换）

`POST /raw/v1/chat/completions`、`GET /raw/v1/models`。基址直接设为 `https://你的域名/raw/v1` 即可，鉴权仍是 `Authorization: Bearer <API_KEY>`。

- **固定服务账号通道**：不读控制台当前策略、不参与 hybrid 故障转移；与 `/vertex/v1` 共享熔断键与 SA 账号轮询序列。未配置 SA 凭证时返回 503，并明确说明 raw 只绑定 SA。
- **跳过全部提示词改写**：顶部注入、输入搬运（含输出侧已生成块剥离）、历史工具承载/字段模板、控制台 system/prefill 注入、预填充兼容（预填充文本不再拼回输出开头）、防截断合成工具（请求体启用字段一律忽略）、控制台生成参数（默认温度/top_p/max_tokens/思考档位/生图尺寸与比例/生图 system_instruction/采样策略）与模型专属参数。生成参数一律使用代码内置默认。
- **保留**：`fake-` 假流式、`-search` 搜索后缀、`[PAY]` 旧前缀剥离、工具调用签名哨兵、Gemini 3.x 轮次兜底（末尾 assistant 作为 model 轮次下发时自动补推动语）、schema 校验（非法工具 parameters 仍 400）、硬编码 `BLOCK_NONE` 安全阈值、生图模型的 4 项图像分类 OFF、Client 复用/重试/熔断/日志/PayGo 层级头，以及完整 SA 额度保护（countTokens 精算 + 预留/结算 + 日期熔断 + 未覆盖 SKU 拒派）。
- **日志**：请求策略标记为 `raw`；`request_start` 结构化字段 `raw_skipped` 列出本次已开启但被忽略的功能键，并逐项打印 `⏭️ [raw 入口] … 未应用于本请求`。

需要预填充回拼或任意提示词改写时，请继续使用 `/vertex/v1` 或主入口。

## SA 会话亲和（保住隐式缓存）

上游隐式缓存**按 GCP project 隔离**（永不跨项目共享）；多个服务账号轮询/随机选号会让同一会话每轮落到不同 project，缓存每轮 cold start。控制台「开关 & 预填充」中的 **SA 会话亲和**（默认关闭）让同一会话优先使用上一次绑定的服务账号凭证，只影响 SA 选号，不涉及 Express Key / Cookie 账号，对所有走 SA 的路径生效（主入口 hybrid 切 SA、`/vertex/v1`、`/raw/v1`）。

- **会话身份**：只用内容指纹——全部 `role=system` 消息 + 直到首条 `role=user` 为止的消息（含首条 user），规范编码（长度前缀、对象键排序、类型标记）后 SHA-256，取前 16 字节（32 hex）。指纹在提示词改写之前的原始请求上计算，因此开启顶部注入等改写后同一会话仍然稳定；无 system 且无 user 时指纹不稳定，不建亲和。
- **绑定模型**：绑定到 **SA 凭证的稳定标识和实际 project**，不保存 SA JSON，也不按共享额度组绑定；旧的仅 project 记录继续可用，成功后补齐凭证；独立 SQLite `STATE_DIR/sa_affinity.sqlite3`；TTL **1 小时、命中即续期（滑动）**；最多 **5000 条**，超出按 `last_seen` 淘汰最旧。
- **选举与写入**：新会话沿用「多 Key 轮询」开关决定轮询或随机；**上游成功后才写绑定**，失败的选择永不被钉住。只有本次真实 prompt token 达到模型缓存门槛才建绑定：6144（`gemini-3.0-flash-preview` / `3.1-pro-preview` / `3.7-flash` / `3.8-flash`）、2048（Gemini 2 家族）、其余 Gemini 3/4 为 4096。token 数直接复用 SA 额度保护里的 countTokens 结果，不额外调用；countTokens 失败则不建亲和，正常派发。
- **换凭证**：绑定凭证不可用时优先找同 project 的健康凭证。若首选被跳过，或请求失败后重试换号，备用凭证的响应通过终态检查后便更新绑定，**同 project 换凭证也会更新**。下一轮优先用新的凭证；失败或流中断不改绑定，已有绑定刷新不受缓存门槛限制。跨 project 换号不能沿用旧 project 的隐式缓存。
- **控制台**：显示当前绑定数、最近命中/新建时间，并提供「清空全部绑定」。对应接口 `GET /api/affinity`、`POST /api/affinity/clear`。

---

## PayGo 流量等级（ST-Vertex-PayGo 方案融合）

融合自 `ST-Vertex-PayGo(-Server)` 的官方「按量共享容量」层级头机制，作用于 **Express 与服务账号**两通道（Cookie 通道走 batchGraphql 不适用）：

| 等级 | 请求头 | 说明 |
|---|---|---|
| `auto`（默认） | global 请求自动打 Priority 头；**生图模型不打**（nano-banana-2.1 官方只支持 Standard PayGo） | 文本模型保持改造前行为 |
| `off` | 无 | 不打任何层级头 |
| `standard` | 仅 `paygo_only=true` 时打 `X-Vertex-AI-LLM-Request-Type: shared` | 绕过预配吞吐、纯按量 |
| `flex` | shared + `X-Vertex-AI-LLM-Shared-Request-Type: flex` + `X-Server-Timeout: 1800` | 允许排队至 30 分钟（同步放大 httpx 超时） |
| `priority` | shared + `X-Vertex-AI-LLM-Shared-Request-Type: priority` | 优先调度 |

**约束**：Flex/Priority 仅对 `location=global` 的请求有效，非 global 自动降级为普通请求并在日志告警。

**降级提示**：打了 priority 头但上游实际返回 `traffic_type=ON_DEMAND` 时，说明上游当时没有空闲算力按优先档处理、已降级为标准档（官方 Priority PayGo 文档的降级判定）。日志会单独发一条 `⚠️ [流量等级] … 优先档已被上游降级为标准档`，请求结束行追加「优先档被降级为标准档」，结构化事件带 `traffic_type` 与 `paygo_downgraded`。花费估算优先采用上游明确返回的 `service_tier`；`traffic_type=ON_DEMAND` 视为 standard；上游元数据无法判定档位时，按实际发送的请求档位估算。降级告警只看 `traffic_type`；若上游同时给出 `service_tier`，统计与 SA 结算以 `service_tier` 为准，告警文案不用于核对最终档位。降级请求的实际计费以 Google 账单为准。

**Flex 客户端超时**：Flex 档把 SDK 的单次请求超时设为 1800 秒（写入 `HttpOptions.timeout=1800000`，该字段单位是毫秒），直连与代理路径一致。旧版本直连时误传 `1800`，实际只有 1.8 秒；走代理时又因 SDK 逐请求传 `timeout=None` 变成不限时。其他档位仍不设客户端超时（SDK 默认不限时）。

## 关于 429 报错与并发控制

429（Resource Exhausted）常因上游限额不足或请求频率过高。项目已内置退避重试，另建议：
- **优先启用「混合自动」通道策略**：Express 被限流时自动切 Cookie 直连兜底，无需人工干预。
- 控制客户端并发频率。
- 适当减小最大输出 Token。
- 配置多个有效 Express Key 并开启轮询。
- 及时更新失效或权限受限的 Google Cookie。

---

## 自建镜像持续化部署（fork 后一键升级）

不依赖原作者的镜像，自己改代码、自己构建、1Panel 一键升级：

1. **Fork `qyh9527/vertex2openai`**到你的 GitHub 账号，clone 后改代码 push（可加 `git remote add upstream https://github.com/bad-woman/vertex2openai` 定期合并原作者的更新）。
2. **CI 已配置**：本分支的 `.github/workflows/docker-image.yml` 依次执行测试、Docker 构建和发布；PR 不发布镜像，main 推送通过前两项后才发布 `latest` 与提交 SHA 标签。自行 fork 后需启用 Actions，并检查 GHCR 包的可见性；仓库公开不代表包一定公开，私有包拉取需登录。
3. **VPS 上改一次**：把 `docker-compose.yml` 的 `image` 改为 `ghcr.io/你的用户名/vertex2openai:latest`，用 1Panel 重建容器。
4. **以后日常**：改代码 → push → Actions 自动出镜像 → 1Panel 点「重建/升级」拉取新 latest → 完成。

**数据不丢**：Cookie、Project ID 与全部控制台设置持久化在挂载卷 `./data:/app/data`（`web_state.json`），升级镜像/重建容器都保留，无需 sqlite。

### 可选：维护者合并原作者更新（非部署要求）

`bad-woman/vertex2openai` 仅作为原作者代码来源，不是本分支的部署仓库。普通升级只需拉取本分支镜像；以下命令仅供主动维护代码差异时使用：

```bash
git remote add upstream https://github.com/bad-woman/vertex2openai.git   # 一次即可
```

原作者更新时，拉取并合并：

```bash
git fetch upstream
git merge upstream/main      # 或 git rebase upstream/main
git push origin main         # 推送后 GHCR CI 自动重新构建镜像
```

⚠️ **冲突提示**：上游更新可能与你改过的文件冲突（本项目常见于 `app/routes/chat_api.py`、`app/api_helpers.py`、`app/main.py` 等）。遇到冲突时手动解决后重新提交即可；合并后运行完整 pytest 与 compileall，再推送。

---

## 后续升级与扩展

- **新增模型**：控制台「📝 编辑模型」弹窗直接添加（持久化、即时生效），或改本地 `vertexModels.json` / 远程 `MODELS_CONFIG_URL` 后在控制台「🌐 获取远程模型」刷新。`model_capabilities.py` 按**家族/版本模式**自动归类（思考方式、采样裁剪、生图比例/分辨率、预填充），**未知/未来型号按"最新代"前向安全处理**。基本即插即用。
- **迁移到 Interactions API**：代码按上游通道解耦（`app/upstreams/` 下各类实现 `BaseUpstream`；能力判定、消息转换、参数构建均可复用），新增一个 `InteractionsUpstream` 并在路由层接入即可。

  现状（核对于 2026-07-26）：
  - **Gemini Developer API 侧**：Interactions API 已于 2026-06 **GA**，官方推荐新项目使用；`generateContent` 被标为 legacy 但继续完整支持。
  - **Agent Platform 侧**：Interactions API 仍标注为 **experimental**。
  - **Express 模式**：REST 面只有 `countTokens` / `generateContent` / `streamGenerateContent` —— **这才是本项目暂不迁移的直接原因**（本项目走的正是 Express 通道）。

---

## 本地开发与检查

```bash
# 语法检查
python -m compileall app

# 自动化测试（推荐 Python 3.11 venv，与 Docker 环境一致）
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r app\requirements.txt pytest pytest-asyncio
.venv\Scripts\python.exe -m pytest tests -q

# 本地启动
cd app
uvicorn main:app --host 0.0.0.0 --port 7860
```
