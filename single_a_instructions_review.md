# 单 A 当前说明与接口

当前由同一个A逐个子任务提交带参数动作草图。默认纯IK、同步执行，可显式开启异步提前规划，见第7节。这里展开实际提示、工具schema及程序附言供审阅；整份文档并非每次API的系统提示。完整原历史和此前审阅留档，审计意见不作为任务提示。

## 本次按用户选择落实的说明

| 项目 | 当前处理 |
|---|---|
| 放置与松爪 | 根据已有观测规划落位，同段下放、松爪、退手，段末核对实际结果 |
| 闭爪后短抬 | 根据真实图像判断，必要时短抬可放在抓取同一草图中，段末复核 |
| 放置选面 | 优先选目的地实际可见的支撑点，结合尺寸和指垫留出退出空间 |
| 另一视角复核 | 证据不足时核对另一视角；有预算且能恢复就继续，具体障碍无法绕过才blocked |
| 子任务与草图 | 每次规划一个子任务；结束或失败后看真实结果继续，不再规定“只有什么情况才拆段” |
| 名称 | 一次execute_actions是一段草图；move内多路点不增加A调用 |

最多连续4条无效回复，格式错误不执行、不占草图段，仍计请求/工具次数。连接超时、EOF及断流按用户授权保留同一现场与输入重发，失败网络和重连时间单列；认证、额度及格式错误不适用。原草图、真实执行前缀、失败位置和未执行后缀可读回；相对EEF在实际入口绑定。手图显示实际与记录过的目标手/整臂，当前状态保留跟踪和失败证据。每个路点编译一次并执行同一份关节轨迹。持物参考保留原点集，世界位置失效、相对手关系与接触警告分别处理。当前工具完整字段见下，数学/配准支持不认证夹持或无碰撞。没有任务坐标配方或跨任务经验读取。

## 草图的含义

A选择几何点、偏移、朝向和关键路点，程序完成坐标换算及IK连续执行。一次execute_actions是一段带几何参数的动作草图，可以覆盖子任务内多个动作和路点；结束或失败后真实结果交回同一A。

## 来源与加载位置

| 文件 | 当前用途 |
|---|---|
| `prompts/task_single.md` | 同一A的持续操作说明；同文发布为usage.md |
| `prompts/table_scan_review.md` | 基础扫描后的采集需求，补拍结束后仅作为历史 |
| `src/sketchik/task_trial.py` | 唯一整任务流程、机器人事实及IK-only说明 |
| `src/sketchik/single_agent.py` | 基础7工具、当前状态、文件资料与真实结果反馈 |
| `src/sketchik/async_planning.py` | 可选同A提前草图、正常直接接续及终态提议 |
| `src/sketchik/task_execution.py` | 无模型客户端的数值编译和逐步执行 |
| `src/sketchik/planning.py` | 独立的图片/会话归档与观察提交对话 |
| `src/sketchik/stage_context.py`、`image_context.py` | 本轮工作上下文与图像窗口，源历史保持 |


## 1．实际说明：`prompts/task_single.md`

来源：[task_single.md](/media/wsqlab/more/kaptainiii/projects/SketchIK/prompts/task_single.md)

```text
# 单 A：按段完成机器人任务

你是持续处理本轮任务的同一个 Agent A。完成 CURRENT.original_task；自己决定对象、任务部位、接触方式、选点、偏移、朝向和动作顺序。初始观察结束后进入操作，优先使用已经提供的资料。

每次规划一个子任务，用 execute_actions 提交一段带参数草图。规划当前子任务时，也要考虑后续子任务。抓取需要短抬验证时，可把接近、闭爪和短抬放在同一段，段末用真实图像复核，无需单独调用一轮规划短抬。程序按顺序执行；草图结束或失败后，你根据真实结果继续当前子任务或规划下一个。按需读取公开资料，已在请求中的图像可直接使用。

异步模式中，当前段（含恢复段）执行时用 draft_next_sketch 提交紧接的完整草图。status=ready 时，根层必填 intent 和 actions。根据已经看到的资料提前规划，未知的执行结果等真实回执。当前段正常完成后，下一段可直接接续，包括抓取、放置和接触操作。preconditions 是可选规划备注，无需额外确认。只有预计当前段会完成整个任务时才提交 status=finish_review，收到实际结果后再 finish 或恢复。失败会作废在途草图，从实际停点继续剩余动作，已完成部分无需重做。

read_image可查看公开图像并登记选点来源，refresh_object可整理或关联当前物体片段。由你根据已有证据决定是否使用这些能力，无需每段固定查图或刷新。

柜子/抽屉操作的结束检查：finish前用read_image查看CURRENT.current_clouds.updated_object_views中对应活动部位的latest局部点图，结合当前双RGB核对目标部位的闭合关系和放置结果。仅将当前实测点作为当前位置证据；历史/预测背景不代表当前闭合，遮挡后看不到物体也不能单独证明已放入。此检查只在操作结束时进行，不要求每段查图或先调用refresh_object。

活动结构可结合当前图和实测面差核对是否到位。用图辨认目标面和参照面，遮挡或测量冲突时距离保持未知。

## 点与姿态

move 的每个 selection.waypoints[j] 都是完整位姿表达式：
- anchor：cloud_point 使用已看点图返回的 view_id、原图整数 pixel_xy；带编号点图须填写该像素所属的实际group_id，G0不可选；无编号的当前点图不填。image_point 使用已看原生图的 observation_id、camera、pixel_xy；current_eef 使用该路点进入时实际EEF。
- reference：要送到锚点加偏移处的参考。eef是工具原点；pad_midpoint/pad_0/pad_1是已知指垫；held_center/held_bottom是有支持的持物点集中心/底部。程序自动按目标朝向换算参考到EEF，直接填点和偏移，不另查XYZ、不再补一次指垫/持物距离。
- offset_m / offset_frame：你依据图和尺寸决定的米制偏移，world为世界轴，tool为目标工具轴。图像左右随视角变，填写 world 偏移时先核对图上的世界轴或坐标。相对移动可用current_eef + reference=eef；每个路点重新取实际EEF。
- orientation：preserve保持完整朝向；或 finger_direction=工具+Z世界方向、closing_axis=工具+X世界方向，两者非零且正交。也接受 rpy_world_rad / rpy_delta_tool_rad。程序计算四元数，不需手算投影或四元数。

execute_actions根层写visible_evidence、held_object_id、held_pose_relation、actions；本工具的source_step和草图段intent可省略。省略source_step时程序绑定本次请求发出时的实际快照，显式填写则必须一致；省略intent不自动编造语义。每个actions[i]写primitive、target_id、intent、selection；运动另写reference_target_id。如果move所有路点均来自同一已看对象点图，可省略reference_target_id，由点图已登记的所属对象确定；原生像素、相对EEF和混合来源仍须明确填写。move路点只放selection.waypoints。target_id是动作对象，reference_target_id是锚点所属对象；stage_support只用于派发快照的原生图支撑点。提前稿用已看过且届时仍有效的具名物体锚点，或用current_eef表达相对位移。

<!-- local-detours -->
对允许改路线的 move，在动作的 intent 里用一句话写明：如果需要改路，这一步的哪些条件必须保持。由你根据当前任务和观测填写。

启用局部绕行时，程序可为符合条件的自由进场、搬运插入最多三个额外路点，或把有实测支撑的落位沿同一平面微调。省略参数时，默认落位微调保持原高度和朝向。需要明确授权某些路点微调时，设置 allow_local_detour=true 和 endpoint_slack（最多 30 毫米、总转角 8°）。推、压等动作需要固定接触路线时，将该条 move 的 allow_local_detour 设为 false。进场和接触可以分成两条 move，放在同一草图里。狭窄抓取可在同一 move 写预抓和抓取位，紧接独立 close；需程序调整抓取位时，用 grasp_pose_slack。若只需保持抓点和夹持方向、腕部可以绕两指连线转动，可在其中设 allow_closing_axis_roll=true，程序会同时检查预抓与合爪进场。
<!-- /local-detours -->

rotate_roll/pitch/yaw绕固定世界X/Y/Z旋转angle_rad并保持当前位置。move保持夹爪命令；set_gripper用open/close；target_id指要改变接触的对象，仅调整夹爪配置而无新对象目标时填null。null不认证空爪，已有持物参考仍因实际夹爪动作退役。wait保持关节和夹爪。长度米，角度弧度，四元数xyzw。

## 当前依据

CURRENT给真实机器人状态、最近回执、失效步、指垫/手部尺寸和可用持物参考。reference_geometry给当前朝向的参考偏移；换朝向时程序重算。手部范围以pad_midpoint为原点、工具轴为坐标，+Z由掌向指尖；接近和退出时，既要对准指垫接触位置，也要给手指和掌部留出通过空间。尺寸与主轴是可见点的范围，不能当作实体长方体、完整形状或单个隔间净空。点云尺寸来自可见表面，可能有少量误差；规划接近、搬运和放置时，可根据观测质量适当留出余量。

抓取时依据实测表面选接触点和闭爪方向，给指背、手掌、腕部和连杆留出进场、转腕和退出空间。

搬运时用持物和手的尺寸估计通过空间；有边沿或凸起时安排足够的途经高度。窄口任务在选抓取姿态时一并考虑持物进出与张爪空间。

尺寸卡中的开口、内唇、局部面及世界方向来自可见表面。用实图分辨外壁、活动部件、入口和内底。未测到的范围保持未知。

点图编号和随图 XYZ 样本帮助理解尺度与位置。可自由选任意有效实测像素，程序负责换算坐标。

每次 execute_actions 声明当前 held_object_id 和 held_pose_relation。空爪时分别填 null 和 none；持物身份不确定时，held_object_id 填 null；相对手位姿关系不确定时，held_pose_relation 填 unknown。闭爪后用真实结果核对是否抓住，需要时可在同段短抬检查。每次执行开闭爪会退役原持物参考。保持同一次抓持时，用当前图核对，需修正相对手位姿时用同次抓持重绑。只有实际需要夹紧或重新抓取时才提交 close。手图蓝色为实际机器人，橙色为记录过的目标姿态，品红或青色为传播的持物形状。回执记录实际停止状态和未派发动作。

changed_objects 只填已经从实际结果观察到变化的物体。变化使旧世界位置失效，成功重定位可按原点 ID 提供新坐标。实际新 close 可用明确关联的干净点集建立持物参考。未移动的静止目的地可继续用原来的实测点。CURRENT 和工具反馈显示剩余预算。格式错误交回同一状态纠正，计入 API 和工具预算；实际运动失败按真实停点处理。

先按任务原文确定物体最终要放在哪里。放置优先选目的地实际可见的支撑点，用持物底部、中心或指垫参考加尺寸偏移。也可结合已知尺寸和当前 EEF 安排相对移动。借用邻近表面作锚点时，偏移仍须指向任务指定的落点。容器整机范围可能包含门板或外壁，不能据此认定内部支撑或物体已经在内腔。

按任务和可见几何选择松爪位置。敞口容器允许从低处落入时，可将物体送到开口内合适的高度，留出张爪空间，到位后松爪。需要平稳贴放时选可见支撑面。下放、松爪、退手可在同一草图完成，段末核对实际落位。

相邻摆放按任务原文辨认方向，结合两物外沿和手部退出空间选落点。

## 可选感知与物体关联

CURRENT.current_clouds列出current_clouds/latest/的固定入口、来源步及运动对象的图片路径和最近展示步。旧请求里的图片不会自行改变。总图在后台更新；read_image读取所请求版本，未完成时才等待，list_dir不等待也不登记已看。同一logical_image_slot的新图替代工作请求中的旧图，原PNG、点表、view_id和完整源历史保留。读取仍计工具和请求成本，不新增相机动作。

shape_motion作用于所引用点集；rigid的原形状图保留同一像素到同一原点ID的映射。正常有效抓持仅按当前EEF更新本次抓持保留点集的坐标和held参考，无需重画形状或每段重读。独立移动或滑落使旧位置失效；读取latest原形状入口时可用已有当前双RGB-D尝试有界刚体配准，完整、唯一且有当前深度支持才开放原点的新坐标，失败则保留历史形状并注明坐标不可用。使用返回的view_id/pixel、偏移和朝向，不另查XYZ；邻物不随模板变换。原图世界轴/高度颜色属于采样时刻，point_time_status给位姿来源及shape_pose_rotation_world（采样世界方向到当前世界方向的旋转）。held自身点在同段运动后不能继续当静止锚点。

当前原生图像素、刚体的_measured图和articulated/unknown的当前局部图提供当前RGB-D实测单点，不恢复旧模板。局部范围可能包含邻物和机器人，选单点须明确reference_target_id；无需先inspect/bind，整片范围也不代表同一物体。旧形状和受支持运动估计可作背景，浅灰表示位置未解决的历史形状；这些背景/预测点不可选，总图也不作点源。活动结构只更新有局部RGB-D运动支持的原点，未匹配部分仍是历史，不推断未测到的部件或隐藏关节。

refresh_object(mode=inspect, object_id=...)可整理已保存的当前双RGB-D，返回编号片段；sources可给已看当前原生图及bounds_xyxy，省略时用完整当前双图。本段新增持物参考矛盾或接触变化时，程序也可准备这些候选，CURRENT.current_geometry_candidates给evidence_id和图片。此步骤不移动相机、不选择身份，也不做整物配准。矩形是搜索窗口，G号是几何片段；一个物体可能多片，一片也可能包含相接物体，最大块或唯一候选不认证身份。机器人过滤可能去掉贴近手部的小表面，不能据此断言部件不存在。

refresh_object(mode=bind)由你明确关联已展示的当前候选，填写candidate_ids、selection_scope、description和visible_evidence，或decision=none且candidate_ids=[]。程序发布片段点图及可见尺寸；普通bind不重定位旧完整模板，不认证夹持或清除接触警告。point_set_scope=one_rigid_object表示所选全部点属于同一刚体，也可只是干净可见部件；混合或不确定填mixed_or_unknown，省略也按混合处理。混合组仍可选单点，不能整组作为持物形状。当前片段不覆盖初始完整模板，旧位置点仍失效。首段草图前先用RGB和局部图核对目标身份。若发现未移动、未接触的物体绑错了，先读全桌G图，再单独调用refresh_object(mode=bind, evidence_id=initial_scene, decision=select)，在candidate_ids中填写正确的G号。程序会重画该对象的局部图；核对新图后再提交首段草图。已移动或接触的对象使用当前候选。尺寸由程序维护。

若确认同一物体仍在爪内但相对手姿态已变，bind可显式设rebind_held_pose=true；无需先提交空动作。它先暂停旧相对手变换并使旧世界点失效，再用干净单刚体片段尝试重定位本次抓持的原点集，不替换点或ID。混合、匹配不足或歧义时保持暂停，当前片段仍可选点；此请求不认证抓持、不清除接触警告，也不恢复旧世界像素。

单纯遮挡时，程序沿用同次抓持的原点集，按当前真实夹爪位姿传播，可直接接续。当前深度与参考冲突，或将相对姿态声明为 changed 时，旧相对位姿暂停。程序可用当前双 RGB-D 尝试恢复刚因深度冲突暂停的同次抓持。匹配须唯一并得到当前深度和指垫间实测表面支持。unchanged 声明不能自行恢复参考。held_bottom 或 held_center 仍不可用时，可用当前实测像素配合指垫，或根据实际手位做相对移动。确需新视角且有可行路线时，可用普通 move 改变腕部朝向或机位，再按需使用新像素或重绑。遮挡和越出画面仍保留未知。

## 任务解释与文件

原任务始终保持原文。任务方向性部位依据结构及参照辨认，不默认是画面左右；更容易放下不等于所指部位。可选task_referents简记原词、当前解释或unresolved、已看图源；只在当前段依赖该解释或解释改变时更新，修改附revision_basis。可选task_context_update只记实施备注。二者均是你的可修正判断，不是新观测或语义认证。

agent_public公开本轮资料：scene.json有全部对象图路径和初始结构；dimensions.json有完整测量；current.json有完整当前证据；geometry/有多角度RGB/height点图及对应JSON/原始NPZ；current_geometry/有当前候选及点源；scene/有含桌面的全景；observations/是原生历史图；hand/是手图；receipts/index.json索引历史草图与回执，sketch文件保留原动作意图、路点表达式及真实执行位置；acquisition/index.json索引已有采集。list_dir列目录，read_text_file分页，read_image按公开路径读图；不移动相机。成功读图后自动登记点源，无需另查坐标。目录列出不代表已看。

默认对象图为源侧正视、一个斜视和采样世界+Z俯视，另一个斜视及同像素height图可读。俯视可能被顶盖遮挡，不认证底面或净空。灰色是未知，深色不自动等于内底；height编码采样时世界Z。显示轴不定义物体语义前后。物体运动后旧原位置失效，只有明确的有效位姿绑定才能将原点ID换算到新坐标；传播和配准均不认证附着。

点云锚点选在实测采样点上。细边和稀疏区的轮廓看起来连着，采样点之间仍可能是空像素。不要猜边缘像素，也不要选灰色区域、遮挡缺口、标签或坐标图例。编号点帮助理解尺寸与坐标，按任务自由选择任何有效实测像素。细边看不清时，换已看过且可选的视角，或用能看清目标的原生RGB-D像素。显示宽度见point_footprint_pixels，初始图为9像素、当前总图3像素、当前局部图1像素。point_footprint_half_width_m是显示半宽，不是物体厚度。

同一A的完整源历史、原图、标定和点表都归档；工作请求保留最新CURRENT/实际图、初始参考和近期完整工具对话，旧资料可读回，不是长期memory。仅公开注册目录可读，不接触密钥、其他项目或仿真物体GT。

程序执行真实 IK 关节轨迹并核对 FK。推动活动部件时先到接触前，再沿当前可见的运动方向接触和施力。中途停滞后按实际手位和物体状态恢复。

已有可靠的当前面差并需要直线推动时，用一份完整草图表达接近、接触、推动到目标面差及退手，而不是把每次短推拆成新子任务。linear_push 的目标是指定活动面相对参考面的期望 signed_offset_m；路点的世界偏移给方向和最大许可行程，不要求手走满行程。程序依据当前实测面差停止；已到目标不继续推，停滞或测量不可用则按真实回执恢复。不要把末端位置误差当成物体离目标还差多少。其余情况按接触几何写普通 move；铰链转动不适用直线推合。

<!-- local-detours -->
需要微调贴面放置末点时，可选静止支撑面的实测锚点，以 held_bottom 表达落位，紧接同一物体的 open。程序对采用支撑接触检查的下放，可以在到位后复核松爪条件；若返回失败，按实际回执继续剩余动作。
<!-- /local-detours -->

操作到位容差5毫米、3°、最大关节误差0.02弧度，补拍位置容差12毫米。数值到位和观测检查仍不认证任务成功，官方成功单独评测。

finish的goal_evidence至少一项逐字引用整个original_task；interpretation独立说明实际部位，visible_evidence说明当前关系，assessment为satisfied/contradicted/unknown。报 success 时核对目标状态与未决部位。有草图记录时，成功报告中引用整个任务的条目要附最新实际结果的原生图，已展示的本步图可直接引用。较早的实拍可说明已遮挡的部分。空爪、原处看不到物体或动作到位，均不足以单独判定成功。一次抓空、选点失效、遮挡或路线卡住后，先根据真实回执选择有证据的下一步。可读另一相机、更新失效坐标、从实际停点换退让方向或分段接近，也可先做仍能完成的独立子任务。已抓稳时，先检查保持当前抓握并微调是否可行，再决定要不要放下换抓。避免原样重试停滞路线。blocked只在预算耗尽，或实际状态和回执说明剩余动作及有据的恢复都无法执行时使用，在summary写明具体限制和已尝试的办法。finish也可无动作更新task_referents。
纯运动未收敛不推定物体移动或强制整物配准。恢复不清除接触警告、不自动执行旧后缀。execution_progress区分完成前缀、失败/未知步骤和未派发后缀；未派发相对EEF点保持原表达式。按实际停止状态规划剩余任务，完整草图可按history_path读回。必要时重新抓取并接回剩余任务，已完成部分不重做。T1最多追加40个物理步。普通动作保持已执行尝试的绝对目标，仍在接近时可继续同一目标。停滞时需要有实测支持的不同路线。T1实际到位后接着执行原草图。接触异常直接复核。T2交回同一个A从真实停止状态重画剩余动作，旧后缀保持未派发。
```

## 2．实际说明：`prompts/table_scan_review.md`

来源：[table_scan_review.md](/media/wsqlab/more/kaptainiii/projects/SketchIK/prompts/table_scan_review.md)

```text
程序已完成全桌基础扫描，由真实 IK 回到初始姿态。绑定前提供一张全桌实测点云斜视，以及由同一批点生成的反向斜视和俯视；可取景时后两张放大桌上物体区域。另有多视角RGB。同一个G号在各图中指向同一组点。先对照各视角的编号和实物外观，再提交绑定。全桌点云保留桌面、所有几何组及未分组的可见点，包括不操作的障碍。G编号只是几何连通片，接触物体可能合组、遮挡可能使一个物体分组。

用 submit_scene_requirements 提交采集需求。objects 列整个任务会接触的对象或部位，component_ids 绑定所见 G 组，required_surfaces 列任务需要的面，missing_surfaces 列尚需补拍的面。不同部位可共用一个 G 组，一个对象也可绑定多个组。沿用已有的可用表面。目录漏掉必要部件时用 source_regions 给原生 RGB 粗框。具体接触点、动作路线和任务结果留到执行阶段。

可选shape_motion说明所选全部点的形状运动。rigid表示选中的点随整体一起改变位姿。若同一选择同时含活动件和会相对它移动的其他部件，即使目标部件本身是刚性的，也填articulated。不清楚填unknown或省略。这是对所选G组和区域的几何判断。

观察对象保留整物及任务接触部件的上下文，不把某个候选隔间单独改名成唯一目的地。description记录可见结构和未决歧义；方向性任务词保留原文，不在此阶段把它解释成某世界方向、最高板后或当前相机左右。观察来源用于采集，具体执行部位留待后续根据完整资料辨认。逐个核对图中G标签实际贴在哪个物体上，不能只按尺寸猜编号。

程序优先选对所需表面有证据的可达机位。开口参考支持从已见入口探索，内侧表面仍等实拍。外形点增多不算内腔补拍成功。默认补拍合计最多 4 次，每组最多 2 次。自动补拍结束后，缺失表面按实际图继续判断。

补拍后，程序复位并交全部接触对象的局部三视角、真实来源、尺寸和完整手部范围，同时保留全景及其他物体范围。同一个A依据届时提供的工具核对身份和必要表面，再提交首段草图。后续工具和字段以实际schema为准，本采集说明不规定后续提交接口。不要重抄对象列表。

补拍时关注任务实际需要辨认的入口、落位区域或接触面。已有视图足以确定落位时，继续规划即可。缺失的测量保持未知，仍可使用已有图像和实测点。全景用于路径判断，接触后按当前观测核对物体位置。

已保存的基础扫描原生图清楚显示入口时，可选填 opening_reference。使用扫描图的 observation_id 和 camera，填圈住入口的 bounds_xyxy 与同一入口平面上的 3–6 个 rim_pixels_xy。内唇只标实际可见侧。回位图可用于辨认物体。找不到合适的扫描图时，省略该字段，照常提交对象绑定和补拍需求。

<!-- observation-sketches -->
本轮可用 request_observation_sketches 请求自行指定补拍方向。若自动补拍后开放 observe_sketch，且仍需观测任务相关表面，可在开爪状态用已展示的 RGB 或点云像素指定观察目标，用 view_from_world 指定观察方向。程序检查 IK，实拍后给出新图。用 finish_observation 结束观察阶段。
```

默认观察阶段只有 `submit_scene_requirements`，补拍由程序执行。仅启用 `--agent-observation-sketches` 的对照实验可以进入以下操作前观察阶段。

```json
[
  {
    "type": "function",
    "function": {
      "name": "observe_sketch",
      "description": "One optional pre-manipulation camera sketch. Select an already displayed point and viewing side, keep the gripper open. Program checks IK and returns actual RGB-D and a rebuilt detail point view.",
      "parameters": {
        "type": "object",
        "properties": {
          "source_step": {
            "type": "integer",
            "minimum": 0
          },
          "object_id": {
            "enum": [
              "<本轮对象ID>"
            ]
          },
          "anchor": {
            "oneOf": [
              {
                "type": "object",
                "properties": {
                  "kind": {
                    "const": "image_point"
                  },
                  "observation_id": {
                    "type": "string",
                    "minLength": 1
                  },
                  "camera": {
                    "enum": [
                      "agentview",
                      "robot0_eye_in_hand"
                    ]
                  },
                  "pixel_xy": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": {
                      "type": "integer",
                      "minimum": 0,
                      "maximum": 1023
                    }
                  }
                },
                "required": [
                  "kind",
                  "observation_id",
                  "camera",
                  "pixel_xy"
                ],
                "additionalProperties": false
              },
              {
                "type": "object",
                "properties": {
                  "kind": {
                    "const": "cloud_point"
                  },
                  "view_id": {
                    "type": "string",
                    "minLength": 1
                  },
                  "pixel_xy": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": {
                      "type": "integer",
                      "minimum": 0,
                      "maximum": 1023
                    }
                  },
                  "group_id": {
                    "type": "integer",
                    "minimum": 0
                  }
                },
                "required": [
                  "kind",
                  "view_id",
                  "pixel_xy"
                ],
                "additionalProperties": false
              }
            ]
          },
          "view_from_world": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {
              "type": "number"
            },
            "description": "Direction FROM the selected point TOWARD the desired wrist camera, in world axes. Use the displayed compass and observed surfaces to choose the side."
          },
          "standoff_m": {
            "type": "number",
            "minimum": 0.18,
            "maximum": 0.75,
            "description": "Optional framing distance in metres; program can increase it for the observed target and hand."
          },
          "intent": {
            "type": "string",
            "minLength": 1
          }
        },
        "required": [
          "source_step",
          "object_id",
          "anchor",
          "view_from_world",
          "intent"
        ],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "finish_observation",
      "description": "Finish the observation stage and return to the manipulation start pose.",
      "parameters": {
        "type": "object",
        "properties": {
          "source_step": {
            "type": "integer",
            "minimum": 0
          }
        },
        "required": [
          "source_step"
        ],
        "additionalProperties": false
      }
    }
  }
]
```

## 3．实际机器人接口

一次execute_actions是一段草图，包含多个按顺序执行的动作。每个move包含1–6个完整位姿路点，夹爪事件单独列为动作；程序不在每个路点后请求A。失败停止未执行后缀，草图结束或失败后把真实结果交回同一个A。

| 控制动作 | 参数作用 |
|---|---|
| move | 点云像素/原生像素/实际EEF锚点，参考、偏移及完整朝向；可含多个路点 |
| rotate_roll / rotate_pitch / rotate_yaw | 绕世界X/Y/Z原地旋转angle_rad |
| set_gripper | command为open/close，steps为停留物理步；target_id=null表示无新对象的配置调整，不认证空爪，实际原持物参考仍退役 |
| wait | 保持关节和夹爪，等待指定物理步 |

下方是默认纯 IK 的执行工具 schema。开启局部绕行会给 `move` 增加本说明中的可选字段。对象 ID 枚举每轮生成，下文使用占位符。观察工具 `submit_scene_requirements` 由 `scene_catalog.binding_schema` 按本轮 G 目录生成。

<details>
<summary>7个执行工具的完整schema</summary>

```json
[
  {
    "type": "function",
    "function": {
      "name": "execute_actions",
      "description": "Submit exactly ONE tool call in this reply, with one ordered sketch in the actions JSON array. Put all actions of this sketch in that array; do not repeat the call or mix it with other tool calls. Each move contains an ordered selection.waypoints array of complete pose objects. Execute actions and waypoints sequentially, preserve the completed prefix and stop the unexecuted suffix on failure. Return actual observations after the sketch or an early failure so the same agent can plan its next segment.",
      "parameters": {
        "type": "object",
        "properties": {
          "source_step": {
            "type": "integer",
            "minimum": 0,
            "description": "Optional echo of the physical snapshot at request send. Omit to use that exact snapshot; a conflicting value is rejected."
          },
          "intent": {
            "type": "string",
            "minLength": 1,
            "description": "Optional batch-purpose note. Action intents remain required; omission does not invent a model statement."
          },
          "visible_evidence": {
            "type": "string",
            "minLength": 1
          },
          "task_context_update": {
            "type": "string",
            "minLength": 1,
            "maxLength": 2400,
            "description": "Optional short implementation/dependency note. Replaces only the previous note, never task_referents. Geometric fit and route estimates belong here, not as evidence of task-part identity."
          },
          "task_referents": {
            "type": "array",
            "maxItems": 8,
            "description": "Optional updates of task-part interpretations, keyed by object_id and a verbatim original-task phrase. Retained independently of route notes. Omit unchanged entries; do not solve unrelated future parts now.",
            "items": {
              "type": "object",
              "properties": {
                "object_id": {
                  "enum": [
                    "<本轮对象ID>"
                  ]
                },
                "task_phrase": {
                  "type": "string",
                  "minLength": 1,
                  "maxLength": 240
                },
                "status": {
                  "enum": [
                    "selected",
                    "unresolved"
                  ]
                },
                "interpretation": {
                  "type": "string",
                  "minLength": 1,
                  "maxLength": 600
                },
                "image_paths": {
                  "type": "array",
                  "items": {
                    "type": "string",
                    "minLength": 1
                  },
                  "minItems": 1,
                  "maxItems": 4
                },
                "revision_basis": {
                  "type": "string",
                  "minLength": 1,
                  "maxLength": 600
                }
              },
              "required": [
                "object_id",
                "task_phrase",
                "status"
              ],
              "additionalProperties": false,
              "allOf": [
                {
                  "if": {
                    "properties": {
                      "status": {
                        "const": "selected"
                      }
                    }
                  },
                  "then": {
                    "required": [
                      "interpretation",
                      "image_paths"
                    ]
                  }
                }
              ]
            }
          },
          "held_object_id": {
            "anyOf": [
              {
                "enum": [
                  "<本轮对象ID>"
                ]
              },
              {
                "type": "null"
              }
            ]
          },
          "held_pose_relation": {
            "enum": [
              "unchanged",
              "changed",
              "unknown",
              "none"
            ]
          },
          "changed_objects": {
            "type": "array",
            "items": {
              "enum": [
                "<本轮对象ID>"
              ]
            },
            "uniqueItems": true,
            "description": "Objects already observed to have changed position/contact. Not the objects you plan to move. Their previous world-point evidence becomes stale even when the proposed action is rejected."
          },
          "actions": {
            "type": "array",
            "items": {
              "oneOf": [
                {
                  "type": "object",
                  "properties": {
                    "primitive": {
                      "const": "move"
                    },
                    "target_id": {
                      "enum": [
                        "<本轮对象ID>"
                      ]
                    },
                    "intent": {
                      "type": "string",
                      "minLength": 1
                    },
                    "selection": {
                      "type": "object",
                      "properties": {
                        "waypoints": {
                          "type": "array",
                          "items": {
                            "type": "object",
                            "properties": {
                              "anchor": {
                                "type": "object",
                                "properties": {
                                  "kind": {
                                    "enum": [
                                      "current_eef",
                                      "cloud_point",
                                      "image_point"
                                    ]
                                  },
                                  "view_id": {
                                    "type": "string",
                                    "minLength": 1
                                  },
                                  "group_id": {
                                    "type": "integer",
                                    "minimum": 0
                                  },
                                  "observation_id": {
                                    "type": "string"
                                  },
                                  "camera": {
                                    "enum": [
                                      "agentview",
                                      "robot0_eye_in_hand"
                                    ]
                                  },
                                  "pixel_xy": {
                                    "type": "array",
                                    "items": {
                                      "type": "integer",
                                      "minimum": 0,
                                      "maximum": 1023
                                    },
                                    "minItems": 2,
                                    "maxItems": 2
                                  }
                                },
                                "required": [
                                  "kind"
                                ],
                                "additionalProperties": false,
                                "description": "Observed surface point, resolved exactly from the saved pixel table at execution; do not estimate its XYZ. current_eef uses the actual EEF at each waypoint entry; ordinary relative EEF translations pair current_eef with reference=eef."
                              },
                              "reference": {
                                "enum": [
                                  "eef",
                                  "pad_0",
                                  "pad_1",
                                  "pad_midpoint",
                                  "held_bottom",
                                  "held_center"
                                ],
                                "description": "Point placed at anchor+offset: eef = grip_site origin; pad_midpoint = midpoint between the two calibrated finger-pad centres; pad_0/pad_1 = one pad centre. Program handles the entire reference-to-EEF compensation at the requested orientation. Do not add that compensation again to offset_m. Point to align with anchor+offset. held_center is the world-axis AABB centre of the associated observed carried points after applying the TARGET orientation; held_bottom uses that same XY centre and min Z, not a single lowest point with unknown XY. The program compensates the EEF offset. These are observed-shape references, not complete object geometry."
                              },
                              "offset_m": {
                                "type": "array",
                                "items": {
                                  "type": "number"
                                },
                                "minItems": 3,
                                "maxItems": 3,
                                "description": "Desired displacement in metres from the observed anchor to the chosen reference point, not to EEF unless reference=eef."
                              },
                              "offset_frame": {
                                "enum": [
                                  "world",
                                  "tool"
                                ],
                                "description": "world uses world XYZ; tool uses the TARGET tool axes, not the current axes."
                              },
                              "orientation": {
                                "anyOf": [
                                  {
                                    "const": "preserve"
                                  },
                                  {
                                    "type": "object",
                                    "properties": {
                                      "rpy_world_rad": {
                                        "type": "array",
                                        "items": {
                                          "type": "number"
                                        },
                                        "minItems": 3,
                                        "maxItems": 3
                                      }
                                    },
                                    "required": [
                                      "rpy_world_rad"
                                    ],
                                    "additionalProperties": false
                                  },
                                  {
                                    "type": "object",
                                    "properties": {
                                      "rpy_delta_tool_rad": {
                                        "type": "array",
                                        "items": {
                                          "type": "number"
                                        },
                                        "minItems": 3,
                                        "maxItems": 3
                                      }
                                    },
                                    "required": [
                                      "rpy_delta_tool_rad"
                                    ],
                                    "additionalProperties": false
                                  },
                                  {
                                    "type": "object",
                                    "properties": {
                                      "finger_direction": {
                                        "type": "array",
                                        "items": {
                                          "type": "number"
                                        },
                                        "minItems": 3,
                                        "maxItems": 3
                                      },
                                      "closing_axis": {
                                        "type": "array",
                                        "items": {
                                          "type": "number"
                                        },
                                        "minItems": 3,
                                        "maxItems": 3
                                      }
                                    },
                                    "required": [
                                      "finger_direction",
                                      "closing_axis"
                                    ],
                                    "additionalProperties": false
                                  }
                                ],
                                "description": "finger_direction = target tool +Z in world, closing_axis = target tool +X in world. Program computes the full quaternion. preserve retains all current axes."
                              }
                            },
                            "required": [
                              "anchor",
                              "reference",
                              "offset_m",
                              "offset_frame",
                              "orientation"
                            ],
                            "additionalProperties": false
                          },
                          "minItems": 1,
                          "maxItems": 6,
                          "description": "Ordered full-pose waypoints of this move. Gripper changes are separate actions in the enclosing sketch."
                        }
                      },
                      "required": [
                        "waypoints"
                      ],
                      "additionalProperties": false
                    },
                    "linear_push": {
                      "type": "object",
                      "properties": {
                        "relation_index": {
                          "type": "integer",
                          "minimum": 0,
                          "description": "Zero-based relation for target_id in CURRENT.articulated_surface_alignment. Choose a relation with status=measured and a numeric signed_offset_m."
                        },
                        "target_offset_m": {
                          "type": "number",
                          "minimum": -0.25,
                          "maximum": 0.25,
                          "description": "Desired signed separation from the reference panel. Stop when measured at or below this offset, or when measured progress or authorized travel ends."
                        },
                        "seat_tolerance_m": {
                          "type": "number",
                          "exclusiveMinimum": 0,
                          "maximum": 0.02,
                          "description": "Optional allowed position error at the immediately preceding pad-contact move on the same observed target. Continue directly if the same panel measurably moved in the authorized push direction and the actual hand pose remains within bounds."
                        }
                      },
                      "required": [
                        "relation_index",
                        "target_offset_m"
                      ],
                      "additionalProperties": false,
                      "description": "One complete straight-push action toward a measured object-effect goal, not one short increment. The target is the moving/reference surface separation, not an EEF displacement. Include its contact approach and withdrawal in the same complete sketch. If the relation is absent or its signed_offset_m is null, plan an ordinary bounded move using the visible contact geometry. For linear_push use exactly one waypoint, current_eef with reference=eef, orientation=preserve, and world offset_m setting the direction and maximum authorized travel. Current measured completion stops early; The controller may compile successive short IK segments from their actual entrances under this SAME total travel ceiling, remeasuring the SAME surface goal without another A call. Arrival at an internal segment does not finish the object interaction. Run without local detour or endpoint slack. Hinged motion needs an authored curved path."
                    },
                    "reference_target_id": {
                      "enum": [
                        "<本轮对象ID>",
                        "stage_support"
                      ],
                      "description": "Owner of the observed anchor. May be omitted only when all move points are cloud_point views of one known object; the program then uses that registered owner. Native pixels, relative EEF moves and rotations require an explicit reference."
                    }
                  },
                  "required": [
                    "primitive",
                    "target_id",
                    "intent",
                    "selection"
                  ],
                  "additionalProperties": false
                },
                {
                  "type": "object",
                  "properties": {
                    "primitive": {
                      "const": "rotate_roll"
                    },
                    "target_id": {
                      "enum": [
                        "<本轮对象ID>"
                      ]
                    },
                    "intent": {
                      "type": "string",
                      "minLength": 1
                    },
                    "selection": {
                      "type": "object",
                      "properties": {
                        "angle_rad": {
                          "type": "number"
                        },
                        "settle_steps": {
                          "type": "integer",
                          "minimum": 0,
                          "maximum": 200
                        }
                      },
                      "required": [
                        "angle_rad"
                      ],
                      "additionalProperties": false
                    },
                    "reference_target_id": {
                      "enum": [
                        "<本轮对象ID>",
                        "stage_support"
                      ],
                      "description": "Owner of the observed anchor. May be omitted only when all move points are cloud_point views of one known object; the program then uses that registered owner. Native pixels, relative EEF moves and rotations require an explicit reference."
                    }
                  },
                  "required": [
                    "primitive",
                    "target_id",
                    "intent",
                    "selection",
                    "reference_target_id"
                  ],
                  "additionalProperties": false
                },
                {
                  "type": "object",
                  "properties": {
                    "primitive": {
                      "const": "rotate_pitch"
                    },
                    "target_id": {
                      "enum": [
                        "<本轮对象ID>"
                      ]
                    },
                    "intent": {
                      "type": "string",
                      "minLength": 1
                    },
                    "selection": {
                      "type": "object",
                      "properties": {
                        "angle_rad": {
                          "type": "number"
                        },
                        "settle_steps": {
                          "type": "integer",
                          "minimum": 0,
                          "maximum": 200
                        }
                      },
                      "required": [
                        "angle_rad"
                      ],
                      "additionalProperties": false
                    },
                    "reference_target_id": {
                      "enum": [
                        "<本轮对象ID>",
                        "stage_support"
                      ],
                      "description": "Owner of the observed anchor. May be omitted only when all move points are cloud_point views of one known object; the program then uses that registered owner. Native pixels, relative EEF moves and rotations require an explicit reference."
                    }
                  },
                  "required": [
                    "primitive",
                    "target_id",
                    "intent",
                    "selection",
                    "reference_target_id"
                  ],
                  "additionalProperties": false
                },
                {
                  "type": "object",
                  "properties": {
                    "primitive": {
                      "const": "rotate_yaw"
                    },
                    "target_id": {
                      "enum": [
                        "<本轮对象ID>"
                      ]
                    },
                    "intent": {
                      "type": "string",
                      "minLength": 1
                    },
                    "selection": {
                      "type": "object",
                      "properties": {
                        "angle_rad": {
                          "type": "number"
                        },
                        "settle_steps": {
                          "type": "integer",
                          "minimum": 0,
                          "maximum": 200
                        }
                      },
                      "required": [
                        "angle_rad"
                      ],
                      "additionalProperties": false
                    },
                    "reference_target_id": {
                      "enum": [
                        "<本轮对象ID>",
                        "stage_support"
                      ],
                      "description": "Owner of the observed anchor. May be omitted only when all move points are cloud_point views of one known object; the program then uses that registered owner. Native pixels, relative EEF moves and rotations require an explicit reference."
                    }
                  },
                  "required": [
                    "primitive",
                    "target_id",
                    "intent",
                    "selection",
                    "reference_target_id"
                  ],
                  "additionalProperties": false
                },
                {
                  "type": "object",
                  "properties": {
                    "primitive": {
                      "const": "set_gripper"
                    },
                    "target_id": {
                      "anyOf": [
                        {
                          "enum": [
                            "<本轮对象ID>"
                          ]
                        },
                        {
                          "type": "null"
                        }
                      ],
                      "description": "Object whose grasp/contact is intentionally changed. Use null when only changing the gripper configuration without a new object target. This does not certify an empty hand; any existing carried reference is still retired."
                    },
                    "intent": {
                      "type": "string",
                      "minLength": 1
                    },
                    "selection": {
                      "type": "object",
                      "properties": {
                        "command": {
                          "enum": [
                            "open",
                            "close"
                          ]
                        },
                        "steps": {
                          "type": "integer",
                          "minimum": 1,
                          "maximum": 200
                        }
                      },
                      "required": [
                        "command"
                      ],
                      "additionalProperties": false
                    }
                  },
                  "required": [
                    "primitive",
                    "target_id",
                    "intent",
                    "selection"
                  ],
                  "additionalProperties": false
                },
                {
                  "type": "object",
                  "properties": {
                    "primitive": {
                      "const": "wait"
                    },
                    "target_id": {
                      "enum": [
                        "<本轮对象ID>"
                      ]
                    },
                    "intent": {
                      "type": "string",
                      "minLength": 1
                    },
                    "selection": {
                      "type": "object",
                      "properties": {
                        "steps": {
                          "type": "integer",
                          "minimum": 1,
                          "maximum": 200
                        }
                      },
                      "required": [],
                      "additionalProperties": false
                    }
                  },
                  "required": [
                    "primitive",
                    "target_id",
                    "intent",
                    "selection"
                  ],
                  "additionalProperties": false
                }
              ]
            },
            "minItems": 1,
            "maxItems": 12,
            "description": "Each item is a complete action: primitive, target_id, intent, selection, and reference_target_id for movement. Move points belong only inside that item’s selection.waypoints array; they are not action items or root fields."
          }
        },
        "required": [
          "visible_evidence",
          "held_object_id",
          "held_pose_relation",
          "actions"
        ],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "list_dir",
      "description": "List only published files/folders in this episode, non-recursively. No motion.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {
            "type": "string"
          },
          "offset": {
            "type": "integer",
            "minimum": 0
          }
        },
        "required": [],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "read_text_file",
      "description": "Read a published UTF-8 file, with explicit pagination. No arbitrary run or project access.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {
            "type": "string",
            "minLength": 1
          },
          "offset": {
            "type": "integer",
            "minimum": 0
          },
          "max_chars": {
            "type": "integer",
            "minimum": 1,
            "maximum": 40000
          }
        },
        "required": [
          "path"
        ],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "read_image",
      "description": "Optionally view an indexed published image, including views not yet in available_sources. A successful read registers its cloud view_id or native pixel source, subject to owner/time checks. latest resolves an immutable version; current local and _measured views provide current measured samples. Reading a rigid latest original-shape entry may attempt supported pose matching; the result states coordinate availability. Current context samples require explicit reference_target_id. No camera motion.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {
            "type": "string",
            "minLength": 1
          }
        },
        "required": [
          "path"
        ],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "get_state",
      "description": "Read current robot and observed geometry facts. No physics or new camera motion.",
      "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "refresh_object",
      "description": "Optional saved RGB-D geometry. Submit exactly one tool call in this reply; do not mix it with other calls. inspect organizes current depth into fragments. bind publishes explicitly selected current fragments; rebind_held_pose can recover the same grasp pose. initial_scene corrects untouched initial identities. measure_parts updates named body or moving-part surfaces. No camera motion, holding or clearance certification.",
      "parameters": {
        "oneOf": [
          {
            "type": "object",
            "properties": {
              "mode": {
                "const": "inspect"
              },
              "object_id": {
                "enum": [
                  "<本轮对象ID>"
                ]
              },
              "source_step": {
                "type": "integer",
                "minimum": 0
              },
              "sources": {
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "description": "Optional current already-viewed native rectangles. Omit for the complete current dual views. Rectangles are search windows, not semantic masks.",
                "items": {
                  "type": "object",
                  "properties": {
                    "observation_id": {
                      "type": "string",
                      "minLength": 1
                    },
                    "camera": {
                      "enum": [
                        "agentview",
                        "robot0_eye_in_hand"
                      ]
                    },
                    "bounds_xyxy": {
                      "type": "array",
                      "items": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 1024
                      },
                      "minItems": 4,
                      "maxItems": 4
                    }
                  },
                  "required": [
                    "observation_id",
                    "camera",
                    "bounds_xyxy"
                  ],
                  "additionalProperties": false
                }
              }
            },
            "required": [
              "mode",
              "object_id"
            ],
            "additionalProperties": false
          },
          {
            "type": "object",
            "properties": {
              "mode": {
                "const": "bind"
              },
              "object_id": {
                "enum": [
                  "<本轮对象ID>"
                ]
              },
              "source_step": {
                "type": "integer",
                "minimum": 0
              },
              "evidence_id": {
                "type": "string",
                "minLength": 1,
                "description": "A displayed current inspection ID; initial_scene is only for correcting untouched initial G identities."
              },
              "candidate_ids": {
                "type": "array",
                "items": {
                  "type": "string",
                  "minLength": 1
                },
                "uniqueItems": true
              },
              "decision": {
                "enum": [
                  "select",
                  "none"
                ]
              },
              "selection_scope": {
                "enum": [
                  "whole_visible_object",
                  "visible_part"
                ]
              },
              "point_set_scope": {
                "enum": [
                  "one_rigid_object",
                  "mixed_or_unknown"
                ],
                "description": "Whether ALL selected points belong to one rigid object, even for a visible part. Mixed or uncertain groups remain selectable for localization but cannot define a carried shape. Omission means mixed_or_unknown; a tight current inspect rectangle can isolate a clean subset."
              },
              "rebind_held_pose": {
                "type": "boolean",
                "description": "Optional explicit visual claim that this same object remains held but its pose relative to the hand changed. Suspends the old relation, then uses a clean one_rigid_object current patch to register the original frozen samples in this same call. Mixed or unsupported matches remain suspended. Does not certify holding or clear contact warnings. Default false."
              },
              "description": {
                "type": "string",
                "minLength": 1
              },
              "visible_evidence": {
                "type": "string",
                "minLength": 1
              }
            },
            "required": [
              "mode",
              "object_id",
              "evidence_id",
              "candidate_ids",
              "decision",
              "visible_evidence"
            ],
            "additionalProperties": false,
            "allOf": [
              {
                "if": {
                  "properties": {
                    "decision": {
                      "const": "select"
                    }
                  }
                },
                "then": {
                  "required": [
                    "selection_scope",
                    "description"
                  ],
                  "properties": {
                    "candidate_ids": {
                      "minItems": 1
                    }
                  }
                },
                "else": {
                  "properties": {
                    "candidate_ids": {
                      "maxItems": 0
                    }
                  }
                }
              }
            ]
          },
          {
            "type": "object",
            "properties": {
              "mode": {
                "const": "measure_parts"
              },
              "object_id": {
                "enum": [
                  "<本轮对象ID>"
                ]
              },
              "source_step": {
                "type": "integer",
                "minimum": 0
              },
              "parts": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "description": "Outline separate visible patches of the named body or moving part. Use several polygons for a frame with a hole. Leave hidden areas and other parts outside the polygons.",
                "items": {
                  "type": "object",
                  "properties": {
                    "object_id": {
                      "enum": [
                        "<本轮对象ID>"
                      ]
                    },
                    "observation_id": {
                      "type": "string",
                      "minLength": 1
                    },
                    "camera": {
                      "enum": [
                        "agentview",
                        "robot0_eye_in_hand"
                      ]
                    },
                    "polygon_xy": {
                      "type": "array",
                      "minItems": 3,
                      "maxItems": 12,
                      "items": {
                        "type": "array",
                        "items": {
                          "type": "integer",
                          "minimum": 0,
                          "maximum": 1023
                        },
                        "minItems": 2,
                        "maxItems": 2
                      }
                    }
                  },
                  "required": [
                    "object_id",
                    "observation_id",
                    "camera",
                    "polygon_xy"
                  ],
                  "additionalProperties": false
                }
              }
            },
            "required": [
              "mode",
              "object_id",
              "parts"
            ],
            "additionalProperties": false
          }
        ]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "finish",
      "description": "Submit exactly one tool call in this reply; do not mix it with other calls. Stop with a visible-evidence assessment. After execution, cite a viewed native image of the latest actual outcome for the full task when reporting success. Use blocked only after recovery and remaining independent work are unavailable in the actual state, or the budget is exhausted. The benchmark is evaluated separately.",
      "parameters": {
        "type": "object",
        "properties": {
          "status": {
            "enum": [
              "success",
              "failure",
              "blocked"
            ]
          },
          "summary": {
            "type": "string",
            "minLength": 1
          },
          "goal_evidence": {
            "type": "array",
            "minItems": 1,
            "items": {
              "type": "object",
              "properties": {
                "goal": {
                  "type": "string",
                  "minLength": 1,
                  "description": "Verbatim original_task text. At least one entry must quote the ENTIRE original_task; optional extra entries may quote its phrases. Put your interpretation separately."
                },
                "interpretation": {
                  "type": "string",
                  "minLength": 1,
                  "description": "Why the observed object/part corresponds to that original phrase; separate from whether the physical relation was achieved."
                },
                "assessment": {
                  "enum": [
                    "satisfied",
                    "contradicted",
                    "unknown"
                  ]
                },
                "image_paths": {
                  "type": "array",
                  "items": {
                    "type": "string",
                    "minLength": 1
                  },
                  "minItems": 1
                },
                "visible_evidence": {
                  "type": "string",
                  "minLength": 1
                }
              },
              "required": [
                "goal",
                "assessment",
                "image_paths",
                "visible_evidence"
              ],
              "additionalProperties": false
            }
          },
          "task_referents": {
            "type": "array",
            "maxItems": 8,
            "description": "Optional updates of task-part interpretations, keyed by object_id and a verbatim original-task phrase. Retained independently of route notes. Omit unchanged entries; do not solve unrelated future parts now.",
            "items": {
              "type": "object",
              "properties": {
                "object_id": {
                  "enum": [
                    "<本轮对象ID>"
                  ]
                },
                "task_phrase": {
                  "type": "string",
                  "minLength": 1,
                  "maxLength": 240
                },
                "status": {
                  "enum": [
                    "selected",
                    "unresolved"
                  ]
                },
                "interpretation": {
                  "type": "string",
                  "minLength": 1,
                  "maxLength": 600
                },
                "image_paths": {
                  "type": "array",
                  "items": {
                    "type": "string",
                    "minLength": 1
                  },
                  "minItems": 1,
                  "maxItems": 4
                },
                "revision_basis": {
                  "type": "string",
                  "minLength": 1,
                  "maxLength": 600
                }
              },
              "required": [
                "object_id",
                "task_phrase",
                "status"
              ],
              "additionalProperties": false,
              "allOf": [
                {
                  "if": {
                    "properties": {
                      "status": {
                        "const": "selected"
                      }
                    }
                  },
                  "then": {
                    "required": [
                      "interpretation",
                      "image_paths"
                    ]
                  }
                }
              ]
            }
          }
        },
        "required": [
          "status",
          "summary",
          "goal_evidence"
        ],
        "additionalProperties": false
      }
    }
  }
]
```

</details>

<details>
<summary>观察接口schema生成函数，来源scene_catalog.py:185</summary>

```python
def binding_schema(catalog, *, allow_observation_sketches=False):
    from .opening_dimensions import opening_source_schema
    text={'type':'string','minLength':1}
    observations_by_camera = {}
    for frame in catalog['table_sources']:
        observations_by_camera.setdefault(frame['camera'], set()).add(frame['observation_id'])
    valid_sources = [{'properties': {'camera': {'const': camera},
                                    'observation_id': {'enum': sorted(ids)}}}
                     for camera, ids in sorted(observations_by_camera.items())]
    opening = opening_source_schema()
    if valid_sources:
        opening['anyOf'] = valid_sources
    else:
        opening['not'] = {}
    source=obj({'observation_id':{'enum':sorted({v['observation_id'] for v in catalog['table_sources']})},
        'camera':{'enum':['agentview','robot0_eye_in_hand']},
        'bounds_xyxy':{'type':'array','items':{'type':'integer','minimum':0,'maximum':1024},
            'minItems':4,'maxItems':4}},['observation_id','camera','bounds_xyxy'])
    item=obj({'object_id':text,'component_ids':{'type':'array','items':{'enum':sorted(catalog['components'])},
        'uniqueItems':True},'source_regions':{'type':'array','items':source,'minItems':1,
            'description':'Optional coarse native-image regions only when G groups omit an essential part. Not contact points.'},'description':text,
        'opening_reference':opening,
        'interactions':{'type':'array','items':text,'minItems':1},
        'shape_motion':{'enum':['rigid','articulated','unknown'],
            'description':'Optional claim about every point in the selected groups and regions. Use rigid only when the selected points move together. A selection spanning parts that move relative to each other is articulated. Omission is unknown.'},
        'required_surfaces':{'type':'array','items':{'enum':['overall_shape','contact_surface','opening','interior_support']},
            'minItems':1,'uniqueItems':True},
        'missing_surfaces':{'type':'array','items':{'enum':['overall_shape','contact_surface','opening','interior_support']},
            'uniqueItems':True,'description':'Surfaces that still need a complementary real view. Empty means reuse baseline for A review.'}},
        ['object_id','component_ids','description','interactions','required_surfaces'])
    item['anyOf']=[{'properties':{'component_ids':{'minItems':1}}},
        {'required':['source_regions']}]
    properties = {'source_step': {'const': catalog['source_step']},
                  'objects': {'type': 'array', 'items': item, 'minItems': 1}}
    if allow_observation_sketches:
        properties['request_observation_sketches'] = {'type': 'boolean', 'description':
            'Request an optional pre-manipulation camera sketch stage if you can improve a needed view by choosing its side.'}
    return obj(properties, ['source_step','objects'])
```

</details>

## 4．程序附言和几何字段释义

以下是清理前实际请求中已出现、在清理后源码中仍逐字存在的固定释义；动态机器人状态、对象ID及数值由本轮生成。错误分支及未出现的动态反馈仍以本轮实际日志为准。完整源文件与旧审阅均保留。

<details>
<summary>展开固定附言原文及当前来源</summary>


来源：[src/sketchik/cloud_extents.py:61](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/cloud_extents.py:61)

```text
observed points above table threshold
```


来源：[src/sketchik/cloud_selection.py:221](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/cloud_selection.py:221)

```text
Frozen point table of this view only; G numbers are not persistent object identities across repackaging or source steps.
```


来源：[src/sketchik/current_geometry.py:115](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/current_geometry.py:115)

```text
Known source-state robot geometry only. Near-robot object samples can also be excluded; inspect raw RGB. Not a collision check.
```


来源：[src/sketchik/current_geometry.py:119](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/current_geometry.py:119)

```text
Narrow measured tabletop band only; raw points stay saved. Not a semantic floor or cavity detector.
```


来源：[src/sketchik/current_geometry.py:120](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/current_geometry.py:120)

```text
Current native-image rectangles are search windows; G groups are visible geometric fragments, not object identities.
```


来源：[src/sketchik/episode_state.py:136](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/episode_state.py:136)

```text
A interpretation of actual images; not program holding certification
```


来源：[src/sketchik/grounding_packet.py:441](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/grounding_packet.py:441)

```text
Measured visible horizontal surfaces in the operation ROI; no semantic floor/roof identity or usable cavity clearance certified
```


来源：[src/sketchik/grounding_packet.py:452](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/grounding_packet.py:452)

```text
Connected observed fragments in the operation ROI. A group may contain multiple touching surfaces; one object may occupy multiple groups. Bounds are visible extents, not usable cavity dimensions.
```


来源：[src/sketchik/hand_observation.py:130](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/hand_observation.py:130)

```text
current observed non-robot near-hand surfaces; identities unassigned
```


来源：[src/sketchik/hand_observation.py:139](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/hand_observation.py:139)

```text
eef_propagated_observed_shape_hypothesis
```


来源：[src/sketchik/hand_observation.py:153](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/hand_observation.py:153)

```text
current actual finger opening projected at the recorded goal, not historical execution
```


来源：[src/sketchik/hand_observation.py:163](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/hand_observation.py:163)

```text
Orange: hypothetical known robot parts. Cyan: supplied associated held-point hypothesis only. Projection/envelope overlap does not certify collision or attachment.
```


来源：[src/sketchik/hand_observation.py:355](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/hand_observation.py:355)

```text
EEF world-centred XY +/-0.22 m, Z +/-0.25 m
```


来源：[src/sketchik/hand_observation.py:360](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/hand_observation.py:360)

```text
Retained observed shape under the current grasp hypothesis, transformed by EEF. Actual RGB slip or separation overrides this prediction.
```


来源：[src/sketchik/held_pose_review.py:24](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/held_pose_review.py:24)

```text
actual_close_event_not_certified_holding
```


来源：[src/sketchik/held_pose_review.py:28](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/held_pose_review.py:28)

```text
Compare actual object BODY pose relative to the pads in labelled previous/current images. Camera/hand rotation alone is not object slip. Holding and unchanged relative pose are separate claims. Predictions and jaw gap alone cannot certify unchanged; use unknown when comparison is insufficient.
```


来源：[src/sketchik/held_pose_review.py:51](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/held_pose_review.py:51)

```text
Previous actual RGB at the last A held claim or actual closing event; not current geometry or certified grasp baseline
```


来源：[src/sketchik/image_axes.py:125](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/image_axes.py:125)

```text
orthographic camera right/down; direction only
```


来源：[src/sketchik/libero.py:168](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/libero.py:168)

```text
top-left pixel origin; camera x right, y down, z forward; depth metres
```


来源：[src/sketchik/object_registration.py:183](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/object_registration.py:183)

```text
insufficient_current_surface_overlap
```


来源：[src/sketchik/object_registration.py:342](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/object_registration.py:342)

```text
nearer_other_initial_instance_identity_is_ambiguous
```


来源：[src/sketchik/object_registration.py:420](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/object_registration.py:420)

```text
Observed workspace XY plus hand/template extent when provided; objects outside this search remain unknown.
```


来源：[src/sketchik/object_registration.py:425](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/object_registration.py:425)

```text
Thresholded rigid pose estimate of earlier observed samples, not new observation, holding or semantic certification. Hidden surfaces remain unknown.
```


来源：[src/sketchik/observed_clearance.py:36](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/observed_clearance.py:36)

```text
current_depth_with_self_and_foreground_occlusion
```


来源：[src/sketchik/observed_clearance.py:107](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/observed_clearance.py:107)

```text
conservative_convex_hull_of_observed_carried_points
```


来源：[src/sketchik/observed_clearance.py:240](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/observed_clearance.py:240)

```text
observed_reference_predicted_by_eef
```


来源：[src/sketchik/observed_dimensions.py:182](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/observed_dimensions.py:182)

```text
Observed horizontal surface within supplied ROI; support, aperture and clearance unverified
```


来源：[src/sketchik/primitives.py:119](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/primitives.py:119)

```text
max(requested_steps,60), limited by remaining episode budget
```


来源：[src/sketchik/primitives.py:122](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/primitives.py:122)

```text
Binary open/close, not a target jaw width. Fewer steps do not request a narrower gap. Settling or a nonzero gap does not certify holding.
```


来源：[src/sketchik/primitives.py:374](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/primitives.py:374)

```text
Measured error reduction only; contact cause and attachment remain unknown
```


来源：[src/sketchik/robot_geometry.py:99](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/robot_geometry.py:99)

```text
Axis projection of the full palm envelope behind the pads, not the distance to its far end alone. Negative means the envelope extends forward of the pad plane; not free space or a collision check.
```


来源：[src/sketchik/robot_geometry.py:105](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/robot_geometry.py:105)

```text
Current robot envelope about pad_midpoint, not solid occupancy or a collision check. Positive tool Z points from palm toward fingertips. Program converts the chosen reference to EEF at the requested orientation; do not add that compensation to offset_m.
```


来源：[src/sketchik/robot_geometry.py:281](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/robot_geometry.py:281)

```text
known robot collision model and actual finger joint state
```


来源：[src/sketchik/robot_geometry.py:290](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/robot_geometry.py:290)

```text
Robot mechanical envelope at this opening; not object dimensions, a grasp proposal or collision-free certification. EEF is not the fingertip or object centre.
```


来源：[src/sketchik/scene_catalog.py:91](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/scene_catalog.py:91)

```text
All observed tabletop geometry, including unbound objects and ungrouped points. Touching objects may merge, occlusion may split them; no hidden completion or collision certification.
```


来源：[src/sketchik/scene_catalog.py:175](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/scene_catalog.py:175)

```text
last_observed; unchanged pose assumed, not verified
```


来源：[src/sketchik/scene_catalog.py:182](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/scene_catalog.py:182)

```text
Historical bounds are not updated poses. A shared group is uncertain if any bound part moved. Unbound objects may also have been bumped; use current RGB.
```


来源：[src/sketchik/scene_catalog.py:255](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/scene_catalog.py:255)

```text
Components bound; program acquires evidence, A confirms semantic surfaces and first sketch next.
```


来源：[src/sketchik/single_agent.py:42](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:42)

```text
Known axes of this native camera at its recorded source_step, rounded for display only. Not object axes or a definition of task front/back. Exact calibration/point conversion stays in the program.
```


来源：[src/sketchik/single_agent.py:59](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:59)

```text
Known rendering directions, not the physical camera pose, object axes or a surface normal.
```


来源：[src/sketchik/single_agent.py:116](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:116)

```text
Offsets include X, Y and Z. These values describe the CURRENT orientation only. For a move the existing compiler recomputes the chosen reference at the TARGET orientation: EEF = anchor + offset - reference_offset. Do not add this compensation again. EEF is not the held centre or bottom. Held references use associated observed points, not verified attachment or complete shape.
```


来源：[src/sketchik/single_agent.py:130](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:130)

```text
Same compiler point set; axes ordered by sample variance, signs arbitrary, small variance gaps imply unstable directions. Not semantic axes or chosen grasp directions.
```


来源：[src/sketchik/single_agent.py:179](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:179)

```text
Current evidence only. Full robot geometry/provenance in current.json and robot_geometry.json; full receipts at receipt_path. Principal projections are observed point spans, not a solid box or a reconstructed centre. Use exact pixels; program computes reference-to-EEF compensation.
```


来源：[src/sketchik/single_agent.py:606](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:606)

```text
Whole observed object and adjacent structure; rectangles/groups are not semantic masks or complete shape.
```


来源：[src/sketchik/single_agent.py:646](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:646)

```text
No recorded owner-motion invalidation; earlier capture time alone does not invalidate an anchor.
```


来源：[src/sketchik/single_agent.py:647](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:647)

```text
Selected point source_step must be at least invalidated_at_step.
```


来源：[src/sketchik/single_agent.py:648](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:648)

```text
Recorded time/owner checks only, not semantic identity or unobserved-motion certification.
```


来源：[src/sketchik/single_agent.py:661](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:661)

```text
Earlier A observation claim; verify against actual evidence before acting
```


来源：[src/sketchik/single_agent.py:662](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:662)

```text
Observed surfaces only. Initial scans become historical after object motion.
```


来源：[src/sketchik/single_agent.py:828](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:828)

```text
G IDs are geometric fragments, not identities. Select the intended visible object/part, multiple fragments or none. No candidate has been chosen automatically.
```


来源：[src/sketchik/single_agent.py:1219](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1219)

```text
All original points retained; observed surfaces only, not live object coordinates.
```


来源：[src/sketchik/single_agent.py:1238](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1238)

```text
Exact saved point table; use view_id and pixel_xy in move. No separate query needed.
```


来源：[src/sketchik/single_agent.py:1387](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1387)

```text
Current episode only; no credentials, simulator object truth, evaluator or other projects.
```


来源：[src/sketchik/single_agent.py:1554](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1554)

```text
Intents are historical model claims, not evidence identifying task parts. Completion records commands/results only; it does not verify task meaning or fulfilment.
```


来源：[src/sketchik/single_agent.py:1652](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1652)

```text
Historical scene/shape references. Check CURRENT owner invalidations before selecting a point. Read an indexed image once before selecting it; additional angles and full metadata remain in scene.json.
```


来源：[src/sketchik/single_agent.py:1672](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1672)

```text
PREVIOUS actual at last held claim or actual close; not current pose or certified holding
```


来源：[src/sketchik/single_agent.py:1680](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1680)

```text
CURRENT is the latest measured state. available_sources lists already-read images; owner/time checks still apply. Pixel + offset + orientation compiles directly. Full evidence: current.json; all readable angles: scene.json.
```


来源：[src/sketchik/single_agent.py:1692](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1692)

```text
Latest actual robot outcome images. Each record identifies its source step. When available, PREVIOUS actual dual RGB supplies the last held-claim or close-event comparison; compare the object against pads and fixed scene across the actual motion, not against a propagated prediction. The structured CURRENT/checkpoint gives current numeric state; older scene references remain historical.
```


来源：[src/sketchik/single_agent.py:1713](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1713)

```text
A task-part interpretation, not verified identity, current coordinates or geometric fit. Source images are historical; motion invalidations still apply. Only new identity/structural evidence revises this interpretation.
```


来源：[src/sketchik/single_agent.py:1790](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1790)

```text
Execution phase request/tool/batch limits; physical steps cover the whole episode including acquisition. Each attempted tool call consumes a tool slot; over-budget replies are rejected before any dispatch.
```


来源：[src/sketchik/single_agent.py:1861](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1861)

```text
Complete acquisition conversation, historical robot states and model judgments; not current evidence.
```


来源：[src/sketchik/single_agent.py:1882](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1882)

```text
Raw acquisition telemetry is historical. All native images and full source data remain readable; no camera motion.
```


来源：[src/sketchik/single_agent.py:1897](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/single_agent.py:1897)

```text
Distinct supplemental wrist views before reset, not current outcomes. All other acquisition images/numeric telemetry remain in acquisition/index.json and observations/.
```


来源：[src/sketchik/stage_context.py:90](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/stage_context.py:90)

```text
serialized text characters with image payloads hashed; not a tokenizer
```


来源：[src/sketchik/stage_context.py:246](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/stage_context.py:246)

```text
Latest single_A_direct_execution CURRENT message and current.json
```


来源：[src/sketchik/stage_context.py:255](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/stage_context.py:255)

```text
Explicit working-context transition within this same A episode. Older complete dialogues remain archived; the recent complete dialogues above are retained verbatim. The structured state below is program evidence, not a model reasoning transcript or task-success certification. Continue from current real outcome, never replay completed actions. Available interfaces are only those in the current tool schema. Old observations and known robot calibration remain in the episode archive; use the available history/file tools to retrieve them when needed.
```


来源：[src/sketchik/step_recovery.py:174](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/step_recovery.py:174)

```text
No remaining T1 allowance or no measured recent progress; do not repeat a stalled command
```


来源：[src/sketchik/surface_evidence.py:32](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/surface_evidence.py:32)

```text
approximate_visible_near_horizontal_pixels_only
```


来源：[src/sketchik/task_execution.py:74](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/task_execution.py:74)

```text
Recorded robot commands/results from the preceding stage; causes and holding are not certified. Do not repeat a stalled goal as a fresh route. Historical recovery usage does not consume the current request allowance.
```


来源：[src/sketchik/task_execution.py:726](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/task_execution.py:726)

```text
Local recovery failed; suffix not executed
```


来源：[src/sketchik/task_execution.py:749](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/task_execution.py:749)

```text
Gripper action changed the previous grasp reference
```


来源：[src/sketchik/task_trial.py:31](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/task_trial.py:31)

```text
Saved with native RGB-D; the program performs coordinate transforms.
```


来源：[src/sketchik/task_trial.py:40](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/task_trial.py:40)

```text
WORLD compass shown in this image; direction only, no point or metric scale.
```


来源：[src/sketchik/task_trial.py:237](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/task_trial.py:237)

```text
Use individual finger lengths/thickness, pad offsets, current jaw gap and the entire palm/crossbar envelope when choosing grasp manner, approach, insertion and withdrawal. The current tool schema defines whether you submit semantics or actual parameters. All dimensions are in EEF tool axes and change world orientation with the hand. The palm may collide even when fingertips fit.
```


来源：[src/sketchik/task_trial.py:263](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/task_trial.py:263)

```text
Only the following submit_scene_requirements request; expires when the acquisition batch ends. Retained later as historical context.
```


来源：[src/sketchik/tools.py:187](/media/wsqlab/more/kaptainiii/projects/SketchIK/src/sketchik/tools.py:187)

```text
Historical RGB, not a new observation
```


</details>

## 5．系统追加与网关工具格式

来源：src/sketchik/task_trial.py

```text
本轮采用 IK-only。程序执行完整位姿 IK，检查关节限位、路径 IK 和 FK，不按点云重叠拦截或改道。点云仍用于定位与持物参考。用实际观察复核抓持、放置和最终状态。
```

来源：.runtime/Flowith2API/internal/service/tool.go；此模板追加当前工具schema及XML调用格式，不含任务策略。

```text
You have access to the following functions. Use them if required:

%s

If a function should be called, return exactly one function_calls XML block.
Include each intended invoke once; do not repeat calls or emit draft blocks.
Follow each tool's limit on mixing calls. Object/array parameters must contain
complete valid JSON with balanced braces/brackets, without outer quotes or Markdown fences.

XML form:
<function_calls>
<invoke name="function_name">
<parameter name="param1">value1</parameter>
</invoke>
</function_calls>

If no function is needed, respond normally.
```

## 6．保留的数据与本轮配置

原生双 RGB-D 默认 512×512，按本轮实际分辨率保存，连同点表、标定、历史图、源码和视频归档。API传输JPEG95已获用户授权；同一A保持完整源历史，工作窗口按公开策略处理，旧图按文件读回，无长期memory。当前用户配置Sol low、65536额度；提供方是否完整执行这些参数不能仅凭本地配置认证。

整任务默认 IK-only，位置容差 5 毫米，使用真实 IK/FK。可显式开启局部绕行实验。每轮从完整初态独立记录，源码哈希及实际结果随运行归档。T1 有既有接触基线时逐步核对实测夹爪间隙与接触边界，扫描中的程序异常直接停止。


## 7．可选异步阶段

当前段正常完成后直接执行同A保存的下一段完整草图，包括抓取、放置、开闭爪和活动结构。没有逐段accept/replan审批阶段或视觉确认开关。语义未知记为未认证，不阻断正常接续、不制造A持物/图像判断。实际反馈随上下文进入后续规划。

仍保留候选哈希/所属运行/批次/请求/物理步/一次消费、实际完成和接触/当前深度矛盾检查。实际用到的点源或held参考必须经当前绑定和真实IK/FK；新抓持epoch按真实夹爪事件更新，不能要求与准备时相同，也不能恢复旧epoch坐标。程序来源单列，不增加A请求/工具次数、不调用apply_assessment。默认同步和IK-only不变。

实际失败：立即退役旧候选并中断仍在生成的HTTP请求，等待连接及线程清理后由同A恢复，不等待旧草图完整生成。完整返回的旧候选只留作不可执行参考；不完整输出保留原始流和取消记录，不伪造工具回复。主动取消不重试、不算格式错误，实际API尝试与已知用量仍计数；上游停止计费未认证。同A依据真实停止状态恢复，恢复段执行期间准备新后续段；不拼接旧后缀、不复用失效点、不重放完成动作。

终态：只有当前正在执行的草图预计结束整个任务时，A可提交finish_review。这只是段末回到正常7工具的提议，不是成功事实或新的机器人动作；同A根据真实反馈finish或继续修复。不为终态检查强制生成wait。

以下为阶段工具实际schema（动作复用7工具中的既有定义）：

```json
{
  "type": "function",
  "function": {
    "name": "draft_next_sketch",
    "description": "Save the complete next-subtask sketch using existing geometry; normal completed execution continues it directly, including gripper and articulated actions. Reason and preconditions are optional. Preconditions are planning notes in a string or a list of strings and never gate dispatch. Future outcomes remain unknown. Use finish_review only when the executing sketch is expected to complete the whole task. The next turn reviews the actual result. Report no outcome in this proposal and do not invent wait actions. No robot or file tools execute in this phase.",
    "parameters": {
      "type": "object",
      "properties": {
        "status": {
          "enum": [
            "ready",
            "finish_review"
          ]
        },
        "reason": {
          "type": "string",
          "minLength": 1
        },
        "preconditions": {
          "anyOf": [
            {
              "type": "string",
              "minLength": 1
            },
            {
              "type": "array",
              "minItems": 1,
              "items": {
                "type": "string",
                "minLength": 1
              }
            }
          ]
        },
        "intent": {
          "type": "string",
          "minLength": 1
        },
        "actions": {
          "type": "array",
          "items": {
            "oneOf": [
              {
                "type": "object",
                "properties": {
                  "primitive": {
                    "const": "move"
                  },
                  "target_id": {
                    "enum": [
                      "<本轮对象ID>"
                    ]
                  },
                  "intent": {
                    "type": "string",
                    "minLength": 1
                  },
                  "selection": {
                    "type": "object",
                    "properties": {
                      "waypoints": {
                        "type": "array",
                        "items": {
                          "type": "object",
                          "properties": {
                            "anchor": {
                              "type": "object",
                              "properties": {
                                "kind": {
                                  "enum": [
                                    "current_eef",
                                    "cloud_point",
                                    "image_point"
                                  ]
                                },
                                "view_id": {
                                  "type": "string",
                                  "minLength": 1
                                },
                                "group_id": {
                                  "type": "integer",
                                  "minimum": 0
                                },
                                "observation_id": {
                                  "type": "string"
                                },
                                "camera": {
                                  "enum": [
                                    "agentview",
                                    "robot0_eye_in_hand"
                                  ]
                                },
                                "pixel_xy": {
                                  "type": "array",
                                  "items": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": 1023
                                  },
                                  "minItems": 2,
                                  "maxItems": 2
                                }
                              },
                              "required": [
                                "kind"
                              ],
                              "additionalProperties": false,
                              "description": "Observed surface point, resolved exactly from the saved pixel table at execution; do not estimate its XYZ. current_eef uses the actual EEF at each waypoint entry; ordinary relative EEF translations pair current_eef with reference=eef."
                            },
                            "reference": {
                              "enum": [
                                "eef",
                                "pad_0",
                                "pad_1",
                                "pad_midpoint",
                                "held_bottom",
                                "held_center"
                              ],
                              "description": "Point placed at anchor+offset: eef = grip_site origin; pad_midpoint = midpoint between the two calibrated finger-pad centres; pad_0/pad_1 = one pad centre. Program handles the entire reference-to-EEF compensation at the requested orientation. Do not add that compensation again to offset_m. Point to align with anchor+offset. held_center is the world-axis AABB centre of the associated observed carried points after applying the TARGET orientation; held_bottom uses that same XY centre and min Z, not a single lowest point with unknown XY. The program compensates the EEF offset. These are observed-shape references, not complete object geometry."
                            },
                            "offset_m": {
                              "type": "array",
                              "items": {
                                "type": "number"
                              },
                              "minItems": 3,
                              "maxItems": 3,
                              "description": "Desired displacement in metres from the observed anchor to the chosen reference point, not to EEF unless reference=eef."
                            },
                            "offset_frame": {
                              "enum": [
                                "world",
                                "tool"
                              ],
                              "description": "world uses world XYZ; tool uses the TARGET tool axes, not the current axes."
                            },
                            "orientation": {
                              "anyOf": [
                                {
                                  "const": "preserve"
                                },
                                {
                                  "type": "object",
                                  "properties": {
                                    "rpy_world_rad": {
                                      "type": "array",
                                      "items": {
                                        "type": "number"
                                      },
                                      "minItems": 3,
                                      "maxItems": 3
                                    }
                                  },
                                  "required": [
                                    "rpy_world_rad"
                                  ],
                                  "additionalProperties": false
                                },
                                {
                                  "type": "object",
                                  "properties": {
                                    "rpy_delta_tool_rad": {
                                      "type": "array",
                                      "items": {
                                        "type": "number"
                                      },
                                      "minItems": 3,
                                      "maxItems": 3
                                    }
                                  },
                                  "required": [
                                    "rpy_delta_tool_rad"
                                  ],
                                  "additionalProperties": false
                                },
                                {
                                  "type": "object",
                                  "properties": {
                                    "finger_direction": {
                                      "type": "array",
                                      "items": {
                                        "type": "number"
                                      },
                                      "minItems": 3,
                                      "maxItems": 3
                                    },
                                    "closing_axis": {
                                      "type": "array",
                                      "items": {
                                        "type": "number"
                                      },
                                      "minItems": 3,
                                      "maxItems": 3
                                    }
                                  },
                                  "required": [
                                    "finger_direction",
                                    "closing_axis"
                                  ],
                                  "additionalProperties": false
                                }
                              ],
                              "description": "finger_direction = target tool +Z in world, closing_axis = target tool +X in world. Program computes the full quaternion. preserve retains all current axes."
                            }
                          },
                          "required": [
                            "anchor",
                            "reference",
                            "offset_m",
                            "offset_frame",
                            "orientation"
                          ],
                          "additionalProperties": false
                        },
                        "minItems": 1,
                        "maxItems": 6,
                        "description": "Ordered full-pose waypoints of this move. Gripper changes are separate actions in the enclosing sketch."
                      }
                    },
                    "required": [
                      "waypoints"
                    ],
                    "additionalProperties": false
                  },
                  "linear_push": {
                    "type": "object",
                    "properties": {
                      "relation_index": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Zero-based relation for target_id in CURRENT.articulated_surface_alignment. Choose a relation with status=measured and a numeric signed_offset_m."
                      },
                      "target_offset_m": {
                        "type": "number",
                        "minimum": -0.25,
                        "maximum": 0.25,
                        "description": "Desired signed separation from the reference panel. Stop when measured at or below this offset, or when measured progress or authorized travel ends."
                      },
                      "seat_tolerance_m": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 0.02,
                        "description": "Optional allowed position error at the immediately preceding pad-contact move on the same observed target. Continue directly if the same panel measurably moved in the authorized push direction and the actual hand pose remains within bounds."
                      }
                    },
                    "required": [
                      "relation_index",
                      "target_offset_m"
                    ],
                    "additionalProperties": false,
                    "description": "One complete straight-push action toward a measured object-effect goal, not one short increment. The target is the moving/reference surface separation, not an EEF displacement. Include its contact approach and withdrawal in the same complete sketch. If the relation is absent or its signed_offset_m is null, plan an ordinary bounded move using the visible contact geometry. For linear_push use exactly one waypoint, current_eef with reference=eef, orientation=preserve, and world offset_m setting the direction and maximum authorized travel. Current measured completion stops early; The controller may compile successive short IK segments from their actual entrances under this SAME total travel ceiling, remeasuring the SAME surface goal without another A call. Arrival at an internal segment does not finish the object interaction. Run without local detour or endpoint slack. Hinged motion needs an authored curved path."
                  },
                  "reference_target_id": {
                    "enum": [
                      "<本轮对象ID>",
                      "stage_support"
                    ],
                    "description": "Owner of the observed anchor. May be omitted only when all move points are cloud_point views of one known object; the program then uses that registered owner. Native pixels, relative EEF moves and rotations require an explicit reference."
                  }
                },
                "required": [
                  "primitive",
                  "target_id",
                  "intent",
                  "selection"
                ],
                "additionalProperties": false
              },
              {
                "type": "object",
                "properties": {
                  "primitive": {
                    "const": "rotate_roll"
                  },
                  "target_id": {
                    "enum": [
                      "<本轮对象ID>"
                    ]
                  },
                  "intent": {
                    "type": "string",
                    "minLength": 1
                  },
                  "selection": {
                    "type": "object",
                    "properties": {
                      "angle_rad": {
                        "type": "number"
                      },
                      "settle_steps": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 200
                      }
                    },
                    "required": [
                      "angle_rad"
                    ],
                    "additionalProperties": false
                  },
                  "reference_target_id": {
                    "enum": [
                      "<本轮对象ID>",
                      "stage_support"
                    ],
                    "description": "Owner of the observed anchor. May be omitted only when all move points are cloud_point views of one known object; the program then uses that registered owner. Native pixels, relative EEF moves and rotations require an explicit reference."
                  }
                },
                "required": [
                  "primitive",
                  "target_id",
                  "intent",
                  "selection",
                  "reference_target_id"
                ],
                "additionalProperties": false
              },
              {
                "type": "object",
                "properties": {
                  "primitive": {
                    "const": "rotate_pitch"
                  },
                  "target_id": {
                    "enum": [
                      "<本轮对象ID>"
                    ]
                  },
                  "intent": {
                    "type": "string",
                    "minLength": 1
                  },
                  "selection": {
                    "type": "object",
                    "properties": {
                      "angle_rad": {
                        "type": "number"
                      },
                      "settle_steps": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 200
                      }
                    },
                    "required": [
                      "angle_rad"
                    ],
                    "additionalProperties": false
                  },
                  "reference_target_id": {
                    "enum": [
                      "<本轮对象ID>",
                      "stage_support"
                    ],
                    "description": "Owner of the observed anchor. May be omitted only when all move points are cloud_point views of one known object; the program then uses that registered owner. Native pixels, relative EEF moves and rotations require an explicit reference."
                  }
                },
                "required": [
                  "primitive",
                  "target_id",
                  "intent",
                  "selection",
                  "reference_target_id"
                ],
                "additionalProperties": false
              },
              {
                "type": "object",
                "properties": {
                  "primitive": {
                    "const": "rotate_yaw"
                  },
                  "target_id": {
                    "enum": [
                      "<本轮对象ID>"
                    ]
                  },
                  "intent": {
                    "type": "string",
                    "minLength": 1
                  },
                  "selection": {
                    "type": "object",
                    "properties": {
                      "angle_rad": {
                        "type": "number"
                      },
                      "settle_steps": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 200
                      }
                    },
                    "required": [
                      "angle_rad"
                    ],
                    "additionalProperties": false
                  },
                  "reference_target_id": {
                    "enum": [
                      "<本轮对象ID>",
                      "stage_support"
                    ],
                    "description": "Owner of the observed anchor. May be omitted only when all move points are cloud_point views of one known object; the program then uses that registered owner. Native pixels, relative EEF moves and rotations require an explicit reference."
                  }
                },
                "required": [
                  "primitive",
                  "target_id",
                  "intent",
                  "selection",
                  "reference_target_id"
                ],
                "additionalProperties": false
              },
              {
                "type": "object",
                "properties": {
                  "primitive": {
                    "const": "set_gripper"
                  },
                  "target_id": {
                    "anyOf": [
                      {
                        "enum": [
                          "<本轮对象ID>"
                        ]
                      },
                      {
                        "type": "null"
                      }
                    ],
                    "description": "Object whose grasp/contact is intentionally changed. Use null when only changing the gripper configuration without a new object target. This does not certify an empty hand; any existing carried reference is still retired."
                  },
                  "intent": {
                    "type": "string",
                    "minLength": 1
                  },
                  "selection": {
                    "type": "object",
                    "properties": {
                      "command": {
                        "enum": [
                          "open",
                          "close"
                        ]
                      },
                      "steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200
                      }
                    },
                    "required": [
                      "command"
                    ],
                    "additionalProperties": false
                  }
                },
                "required": [
                  "primitive",
                  "target_id",
                  "intent",
                  "selection"
                ],
                "additionalProperties": false
              },
              {
                "type": "object",
                "properties": {
                  "primitive": {
                    "const": "wait"
                  },
                  "target_id": {
                    "enum": [
                      "<本轮对象ID>"
                    ]
                  },
                  "intent": {
                    "type": "string",
                    "minLength": 1
                  },
                  "selection": {
                    "type": "object",
                    "properties": {
                      "steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200
                      }
                    },
                    "required": [],
                    "additionalProperties": false
                  }
                },
                "required": [
                  "primitive",
                  "target_id",
                  "intent",
                  "selection"
                ],
                "additionalProperties": false
              }
            ]
          },
          "minItems": 1,
          "maxItems": 12,
          "description": "Each item is a complete action: primitive, target_id, intent, selection, and reference_target_id for movement. Move points belong only inside that item’s selection.waypoints array; they are not action items or root fields."
        }
      },
      "required": [
        "status"
      ],
      "additionalProperties": false,
      "allOf": [
        {
          "if": {
            "properties": {
              "status": {
                "const": "ready"
              }
            }
          },
          "then": {
            "required": [
              "intent",
              "actions"
            ]
          },
          "else": {
            "not": {
              "anyOf": [
                {
                  "required": [
                    "preconditions"
                  ]
                },
                {
                  "required": [
                    "intent"
                  ]
                },
                {
                  "required": [
                    "actions"
                  ]
                }
              ]
            }
          }
        }
      ]
    }
  }
}
```

Sol low/65536、原始图/精确点表、同一步复用和后台总图、原手图画法、完整源历史均保留。协议71旧轮官方true但自动0次/549.177秒保留原档，不重解释为本版在线结果。用户随后重新授权继续，协议72单轮完整初态Task0官方true，3次自动派发、1次实际运动失败由同A恢复，操作阶段8次A请求；原始664.576秒含登录过期暂停282.281秒。源码/提示与离线冻结哈希一致，完整结果见.runtime/task0_async72_run_review.json；单轮不认证稳定提速。
