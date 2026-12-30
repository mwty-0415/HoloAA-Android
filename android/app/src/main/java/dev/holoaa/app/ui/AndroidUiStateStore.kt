package dev.holoaa.app.ui

import android.content.Context
import dev.holoaa.app.bridge.AndroidHostBridge
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.NumberFormat
import java.util.Locale
import java.util.concurrent.Executors

/**
 * 移动端全量配置与多任务连续队列共享状态仓库。
 *
 * - 供 MainActivity 与 FloatingControlService 共同读写；
 * - 底层通过 AndroidHostBridge 的 `loadUiState()` / `saveUiState()` 原子持久化至
 *   `<files_dir>/android_ui_state.json`，并保留本地内存缓存与单线程串行落盘；
 * - 严格守卫 0 钻石红线（道具回体仅用恢复饮料，绝不消耗红/蓝钻石）与推送凭据脱敏。
 */
object AndroidUiStateStore {

    const val TASK_DAILY = "daily"
    const val TASK_CLEAR_SOLO = "clear_solo"
    const val TASK_MULTI_GRADE = "multi_grade"
    const val TASK_MULTI_PARTY = "multi_party"
    const val TASK_TARGET_SCORE = "target_score"
    const val TASK_AP_S = "ap_s"
    const val TASK_BOARD = "board"
    const val TASK_STANDALONE = "standalone"

    val ALL_TASK_KEYS: List<String> = listOf(
        TASK_DAILY,
        TASK_CLEAR_SOLO,
        TASK_MULTI_GRADE,
        TASK_MULTI_PARTY,
        TASK_TARGET_SCORE,
        TASK_AP_S,
        TASK_BOARD,
        TASK_STANDALONE,
    )

    val PLAY_METHOD_VALUES: List<String> = listOf("chart", "vision", "auto_ticket")
    val PLAY_METHOD_LABELS: List<String> = listOf("看谱打歌（推荐）", "实时视觉打歌", "游戏内置 AUTO")

    val STANDALONE_PLAY_METHOD_VALUES: List<String> = listOf("chart", "vision")
    val STANDALONE_PLAY_METHOD_LABELS: List<String> = listOf("看谱打歌（10指）", "实时视觉打歌")

    val DIFFICULTY_VALUES: List<String> = listOf("expert", "hard", "normal", "easy")

    val SONG_MODE_VALUES: List<String> = listOf("current", "random", "list")
    val SONG_MODE_LABELS: List<String> = listOf("当前曲目 (current)", "每局随机 (random)", "歌单轮询 (list)")

    val LB_COST_OPTIONS: List<String> = listOf("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "自动", "保持设置")

    val APS_TARGET_VALUES: List<String> = listOf("both", "ap", "s")
    val APS_TARGET_LABELS: List<String> = listOf("补 AP+S", "仅补 AP", "仅补 S")

    val NOTIFY_CHANNEL_VALUES: List<String> = listOf("", "ntfy", "serverchan", "bark", "webhook")
    val NOTIFY_CHANNEL_LABELS: List<String> = listOf("关闭", "ntfy", "Server酱", "Bark", "Webhook")

    data class HumanizeConfig(
        val enabled: Boolean = false,
        val count: Int = 8,
        val minMs: Double = 28.0,
        val maxMs: Double = 42.0,
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("chart_humanize_enabled", enabled)
            put("chart_humanize_count", count.coerceIn(0, 500))
            put("chart_humanize_min_ms", minMs.coerceIn(0.0, 120.0))
            put("chart_humanize_max_ms", maxMs.coerceIn(0.0, 120.0))
        }

        fun applyToStepPayload(payload: JSONObject, isChart: Boolean) {
            if (isChart && enabled) {
                val lo = minMs.coerceIn(0.0, 120.0)
                val hi = maxMs.coerceIn(0.0, 120.0)
                payload.put("chart_humanize_enabled", true)
                payload.put("chart_humanize_count", count.coerceIn(0, 500))
                payload.put("chart_humanize_min_ms", minOf(lo, hi))
                payload.put("chart_humanize_max_ms", maxOf(lo, hi))
            } else {
                payload.put("chart_humanize_enabled", false)
                payload.put("chart_humanize_count", 0)
            }
        }

        companion object {
            fun fromJson(obj: JSONObject?): HumanizeConfig {
                if (obj == null) return HumanizeConfig()
                val lo = obj.optDouble("chart_humanize_min_ms", 28.0).coerceIn(0.0, 120.0)
                val hi = obj.optDouble("chart_humanize_max_ms", 42.0).coerceIn(0.0, 120.0)
                return HumanizeConfig(
                    enabled = obj.optBoolean("chart_humanize_enabled", false),
                    count = obj.optInt("chart_humanize_count", 8).coerceIn(0, 500),
                    minMs = minOf(lo, hi),
                    maxMs = maxOf(lo, hi),
                )
            }
        }
    }

    data class QueueItem(
        val taskKey: String,
        val enabled: Boolean,
    )

    data class DailyConfig(
        val park: Boolean = true,
        val capsule: Boolean = true,
        val missions: Boolean = true,
        val pass: Boolean = true,
        val event: Boolean = true,
        val shop: Boolean = true,
        val gifts: Boolean = true,
    ) {
        fun selectedJobs(): List<String> = buildList {
            if (park) add("park")
            if (capsule) add("capsule")
            if (missions) add("missions")
            if (pass) add("pass")
            if (event) add("event")
            if (shop) add("shop")
            if (gifts) add("gifts")
        }

        fun toJson(): JSONObject = JSONObject().apply {
            put("park", park)
            put("capsule", capsule)
            put("missions", missions)
            put("pass", pass)
            put("event", event)
            put("shop", shop)
            put("gifts", gifts)
        }

        companion object {
            fun fromJson(obj: JSONObject?): DailyConfig {
                if (obj == null) return DailyConfig()
                return DailyConfig(
                    park = obj.optBoolean("park", true),
                    capsule = obj.optBoolean("capsule", true),
                    missions = obj.optBoolean("missions", true),
                    pass = obj.optBoolean("pass", true),
                    event = obj.optBoolean("event", true),
                    shop = obj.optBoolean("shop", true),
                    gifts = obj.optBoolean("gifts", true),
                )
            }
        }
    }

    data class LiveTaskConfig(
        val playMethod: String = "chart",
        val difficulty: String = "expert",
        val songMode: String = "current",
        val song: String = "",
        val songList: String = "",
        val lbCost: String = "自动",
        val runs: Int = 0,
        val clearBoost: Boolean = true,
        val lbRefill: Boolean = false,
        val lbRefillLimit: Int = 0,
        val targetEventPt: Long = 0L,
        val targetEventBadges: Long = 0L,
        val targetScore: Long = 0L,
        val multiPickup: Boolean = true,
        val multiReselectLeader: Boolean = false,
        val humanize: HumanizeConfig = HumanizeConfig(),
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("play_method", playMethod)
            put("difficulty", difficulty)
            put("song_mode", songMode)
            put("song", song)
            put("song_list", songList)
            put("lb_cost", lbCost)
            put("runs", runs.coerceAtLeast(0))
            put("clear_boost", clearBoost)
            put("lb_refill", lbRefill)
            put("lb_refill_limit", lbRefillLimit.coerceAtLeast(0))
            put("target_event_pt", targetEventPt.coerceAtLeast(0L))
            put("target_event_badges", targetEventBadges.coerceAtLeast(0L))
            put("target_score", targetScore.coerceAtLeast(0L))
            put("multi_pickup", multiPickup)
            put("multi_reselect_leader", multiReselectLeader)
            put("humanize", humanize.toJson())
        }

        companion object {
            fun fromJson(obj: JSONObject?, defaults: LiveTaskConfig): LiveTaskConfig {
                if (obj == null) return defaults
                val pm = obj.optString("play_method", defaults.playMethod).lowercase(Locale.US)
                val diff = obj.optString("difficulty", defaults.difficulty).lowercase(Locale.US)
                val sm = obj.optString("song_mode", defaults.songMode).lowercase(Locale.US)
                val lb = obj.optString("lb_cost", defaults.lbCost)
                return LiveTaskConfig(
                    playMethod = if (pm in PLAY_METHOD_VALUES) pm else defaults.playMethod,
                    difficulty = if (diff in DIFFICULTY_VALUES) diff else defaults.difficulty,
                    songMode = if (sm in SONG_MODE_VALUES) sm else defaults.songMode,
                    song = obj.optString("song", defaults.song),
                    songList = obj.optString("song_list", defaults.songList),
                    lbCost = if (lb in LB_COST_OPTIONS) lb else defaults.lbCost,
                    runs = obj.optInt("runs", defaults.runs).coerceAtLeast(0),
                    clearBoost = obj.optBoolean("clear_boost", defaults.clearBoost),
                    lbRefill = obj.optBoolean("lb_refill", defaults.lbRefill),
                    lbRefillLimit = obj.optInt("lb_refill_limit", defaults.lbRefillLimit).coerceAtLeast(0),
                    targetEventPt = obj.optLong("target_event_pt", defaults.targetEventPt).coerceAtLeast(0L),
                    targetEventBadges = obj.optLong("target_event_badges", defaults.targetEventBadges).coerceAtLeast(0L),
                    targetScore = obj.optLong("target_score", defaults.targetScore).coerceAtLeast(0L),
                    multiPickup = obj.optBoolean("multi_pickup", defaults.multiPickup),
                    multiReselectLeader = obj.optBoolean("multi_reselect_leader", defaults.multiReselectLeader),
                    humanize = HumanizeConfig.fromJson(obj.optJSONObject("humanize")),
                )
            }
        }
    }

    data class ApSConfig(
        val target: String = "both",
        val playMethod: String = "chart",
        val diffEasy: Boolean = false,
        val diffNormal: Boolean = false,
        val diffHard: Boolean = false,
        val diffExpert: Boolean = true,
        val maxRetries: Int = 2,
        val runs: Int = 0,
        val lbCost: String = "0",
        val useFilter: Boolean = true,
        val lbRefill: Boolean = false,
        val lbRefillLimit: Int = 0,
        val humanize: HumanizeConfig = HumanizeConfig(),
    ) {
        fun difficultiesString(): String {
            if (diffEasy && diffNormal && diffHard && diffExpert) return "all"
            val parts = buildList {
                if (diffEasy) add("easy")
                if (diffNormal) add("normal")
                if (diffHard) add("hard")
                if (diffExpert) add("expert")
            }
            return parts.joinToString(",")
        }

        fun toJson(): JSONObject = JSONObject().apply {
            put("ap_s_target", target)
            put("play_method", playMethod)
            put("diff_easy", diffEasy)
            put("diff_normal", diffNormal)
            put("diff_hard", diffHard)
            put("diff_expert", diffExpert)
            put("ap_s_max_retries", maxRetries.coerceAtLeast(1))
            put("runs", runs.coerceAtLeast(0))
            put("lb_cost", lbCost)
            put("ap_s_use_filter", useFilter)
            put("lb_refill", lbRefill)
            put("lb_refill_limit", lbRefillLimit.coerceAtLeast(0))
            put("humanize", humanize.toJson())
        }

        companion object {
            fun fromJson(obj: JSONObject?): ApSConfig {
                if (obj == null) return ApSConfig()
                val tgt = obj.optString("ap_s_target", "both").lowercase(Locale.US)
                val pm = obj.optString("play_method", "chart").lowercase(Locale.US)
                val lb = obj.optString("lb_cost", "0")
                return ApSConfig(
                    target = if (tgt in APS_TARGET_VALUES) tgt else "both",
                    playMethod = if (pm in PLAY_METHOD_VALUES) pm else "chart",
                    diffEasy = obj.optBoolean("diff_easy", false),
                    diffNormal = obj.optBoolean("diff_normal", false),
                    diffHard = obj.optBoolean("diff_hard", false),
                    diffExpert = obj.optBoolean("diff_expert", true),
                    maxRetries = obj.optInt("ap_s_max_retries", 2).coerceAtLeast(1),
                    runs = obj.optInt("runs", 0).coerceAtLeast(0),
                    lbCost = if (lb in LB_COST_OPTIONS) lb else "0",
                    useFilter = obj.optBoolean("ap_s_use_filter", true),
                    lbRefill = obj.optBoolean("lb_refill", false),
                    lbRefillLimit = obj.optInt("lb_refill_limit", 0).coerceAtLeast(0),
                    humanize = HumanizeConfig.fromJson(obj.optJSONObject("humanize")),
                )
            }
        }
    }

    data class BoardConfig(
        val fastPath: Boolean = true,
        val equipConnectCards: Boolean = true,
        val skipIfMatched: Boolean = true,
        val reconcile: Boolean = false,
        val dryRun: Boolean = false,
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("fast_path", fastPath)
            put("equip_connect_cards", equipConnectCards)
            put("skip_if_matched", skipIfMatched)
            put("reconcile", reconcile)
            put("dry_run", dryRun)
        }

        companion object {
            fun fromJson(obj: JSONObject?): BoardConfig {
                if (obj == null) return BoardConfig()
                return BoardConfig(
                    fastPath = obj.optBoolean("fast_path", true),
                    equipConnectCards = obj.optBoolean("equip_connect_cards", true),
                    skipIfMatched = obj.optBoolean("skip_if_matched", true),
                    reconcile = obj.optBoolean("reconcile", false),
                    dryRun = obj.optBoolean("dry_run", false),
                )
            }
        }
    }

    data class StandaloneConfig(
        val playMethod: String = "chart",
        val songQuery: String = "",
        val autoDetect: Boolean = true,
        val difficulty: String = "expert",
        val loopMode: Boolean = true,
        val noLifeGuard: Boolean = true,
        val humanize: HumanizeConfig = HumanizeConfig(),
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("play_method", playMethod)
            put("song_query", songQuery)
            put("auto_detect", autoDetect)
            put("difficulty", difficulty)
            put("loop_mode", loopMode)
            put("no_life_guard", noLifeGuard)
            put("humanize", humanize.toJson())
        }

        companion object {
            fun fromJson(obj: JSONObject?): StandaloneConfig {
                if (obj == null) return StandaloneConfig()
                val pm = obj.optString("play_method", "chart").lowercase(Locale.US)
                val diff = obj.optString("difficulty", "expert").lowercase(Locale.US)
                return StandaloneConfig(
                    playMethod = if (pm in STANDALONE_PLAY_METHOD_VALUES) pm else "chart",
                    songQuery = obj.optString("song_query", ""),
                    autoDetect = obj.optBoolean("auto_detect", true),
                    difficulty = if (diff in DIFFICULTY_VALUES) diff else "expert",
                    loopMode = obj.optBoolean("loop_mode", true),
                    noLifeGuard = obj.optBoolean("no_life_guard", true),
                    humanize = HumanizeConfig.fromJson(obj.optJSONObject("humanize")),
                )
            }
        }
    }

    fun defaultClearSolo(): LiveTaskConfig = LiveTaskConfig(
        playMethod = "chart",
        difficulty = "expert",
        songMode = "current",
        lbCost = "自动",
        clearBoost = true,
        multiPickup = false,
        multiReselectLeader = false,
    )

    fun defaultMultiGrade(): LiveTaskConfig = LiveTaskConfig(
        playMethod = "chart",
        difficulty = "expert",
        songMode = "current",
        lbCost = "自动",
        clearBoost = true,
        multiPickup = true,
        multiReselectLeader = false,
    )

    fun defaultMultiParty(): LiveTaskConfig = LiveTaskConfig(
        playMethod = "chart",
        difficulty = "expert",
        songMode = "current",
        lbCost = "0",
        clearBoost = false,
        multiPickup = true,
        multiReselectLeader = false,
    )

    fun defaultTargetScore(): LiveTaskConfig = LiveTaskConfig(
        playMethod = "chart",
        difficulty = "expert",
        songMode = "current",
        lbCost = "0",
        clearBoost = false,
        targetScore = 0L,
        multiPickup = false,
        multiReselectLeader = false,
    )

    fun defaultQueueItems(): List<QueueItem> = listOf(
        QueueItem(TASK_DAILY, true),
        QueueItem(TASK_CLEAR_SOLO, true),
        QueueItem(TASK_MULTI_GRADE, false),
        QueueItem(TASK_MULTI_PARTY, false),
        QueueItem(TASK_TARGET_SCORE, false),
        QueueItem(TASK_AP_S, false),
        QueueItem(TASK_BOARD, false),
        QueueItem(TASK_STANDALONE, false),
    )

    data class AndroidUiState(
        val offsetMs: Double = -20.0,
        val visionOffsetMs: Double = 0.0,
        val noteSpeed: Double = 10.0,
        val continueOnError: Boolean = true,
        val notifyChannel: String = "",
        val notifyTarget: String = "",
        val notifyEventDone: Boolean = true,
        val notifyEventError: Boolean = true,
        val notifyEventMaintenance: Boolean = true,
        val selectedEditMode: String = TASK_DAILY,
        val daily: DailyConfig = DailyConfig(),
        val clearSolo: LiveTaskConfig = defaultClearSolo(),
        val multiGrade: LiveTaskConfig = defaultMultiGrade(),
        val multiParty: LiveTaskConfig = defaultMultiParty(),
        val targetScore: LiveTaskConfig = defaultTargetScore(),
        val apS: ApSConfig = ApSConfig(),
        val board: BoardConfig = BoardConfig(),
        val standalone: StandaloneConfig = StandaloneConfig(),
        val queueItems: List<QueueItem> = defaultQueueItems(),
    ) {
        fun notifyEventsString(): String = buildList {
            if (notifyEventDone) add("done")
            if (notifyEventError) add("error")
            if (notifyEventMaintenance) add("maintenance")
        }.joinToString(",").ifEmpty { "done,error,maintenance" }

        fun toJson(): JSONObject = JSONObject().apply {
            put("schema_version", 2)
            put("offset_ms", offsetMs)
            put("vision_offset_ms", visionOffsetMs)
            put("note_speed", noteSpeed.coerceIn(1.0, 15.0))
            put("continue_on_error", continueOnError)
            // 顶层保留 notify_* 字段，与 Python android_entry.py init_runtime / save_ui_state 自动同步
            put("notify_channel", notifyChannel)
            put("notify_target", notifyTarget)
            put("notify_events", notifyEventsString())
            put("selected_edit_mode", selectedEditMode)
            put(TASK_DAILY, daily.toJson())
            put(TASK_CLEAR_SOLO, clearSolo.toJson())
            put(TASK_MULTI_GRADE, multiGrade.toJson())
            put(TASK_MULTI_PARTY, multiParty.toJson())
            put(TASK_TARGET_SCORE, targetScore.toJson())
            put(TASK_AP_S, apS.toJson())
            put(TASK_BOARD, board.toJson())
            put(TASK_STANDALONE, standalone.toJson())
            val qArr = JSONArray()
            for (q in normalizeQueueItems(queueItems)) {
                qArr.put(
                    JSONObject().apply {
                        put("task_key", q.taskKey)
                        put("enabled", q.enabled)
                    },
                )
            }
            put("queue_items", qArr)
        }

        companion object {
            fun fromJson(obj: JSONObject?): AndroidUiState {
                if (obj == null) return AndroidUiState()
                val rawCh = obj.optString("notify_channel", "").trim().lowercase(Locale.US)
                val ch = if (rawCh in NOTIFY_CHANNEL_VALUES) rawCh else ""
                val evSet = obj.optString("notify_events", "done,error,maintenance")
                    .split(",")
                    .map { it.trim().lowercase(Locale.US) }
                    .filter { it.isNotEmpty() }
                    .toSet()
                val hasEv = evSet.isNotEmpty()
                val rawEdit = obj.optString("selected_edit_mode", TASK_DAILY).trim().lowercase(Locale.US)
                val editMode = if (rawEdit in ALL_TASK_KEYS) rawEdit else TASK_DAILY

                val parsedQueue = mutableListOf<QueueItem>()
                val qArr = obj.optJSONArray("queue_items")
                if (qArr != null) {
                    for (i in 0 until qArr.length()) {
                        val item = qArr.optJSONObject(i) ?: continue
                        val key = item.optString("task_key", "").trim().lowercase(Locale.US)
                        if (key in ALL_TASK_KEYS) {
                            parsedQueue.add(QueueItem(key, item.optBoolean("enabled", false)))
                        }
                    }
                }

                return AndroidUiState(
                    offsetMs = obj.optDouble("offset_ms", -20.0),
                    visionOffsetMs = obj.optDouble("vision_offset_ms", 0.0),
                    noteSpeed = obj.optDouble("note_speed", 10.0).coerceIn(1.0, 15.0),
                    continueOnError = obj.optBoolean("continue_on_error", true),
                    notifyChannel = ch,
                    notifyTarget = obj.optString("notify_target", ""),
                    notifyEventDone = if (hasEv) ("done" in evSet) else true,
                    notifyEventError = if (hasEv) ("error" in evSet) else true,
                    notifyEventMaintenance = if (hasEv) ("maintenance" in evSet) else true,
                    selectedEditMode = editMode,
                    daily = DailyConfig.fromJson(obj.optJSONObject(TASK_DAILY)),
                    clearSolo = LiveTaskConfig.fromJson(obj.optJSONObject(TASK_CLEAR_SOLO), defaultClearSolo()),
                    multiGrade = LiveTaskConfig.fromJson(obj.optJSONObject(TASK_MULTI_GRADE), defaultMultiGrade()),
                    multiParty = LiveTaskConfig.fromJson(obj.optJSONObject(TASK_MULTI_PARTY), defaultMultiParty()),
                    targetScore = LiveTaskConfig.fromJson(obj.optJSONObject(TASK_TARGET_SCORE), defaultTargetScore()),
                    apS = ApSConfig.fromJson(obj.optJSONObject(TASK_AP_S)),
                    board = BoardConfig.fromJson(obj.optJSONObject(TASK_BOARD)),
                    standalone = StandaloneConfig.fromJson(obj.optJSONObject(TASK_STANDALONE)),
                    queueItems = if (parsedQueue.isNotEmpty()) {
                        normalizeQueueItems(parsedQueue)
                    } else {
                        defaultQueueItems()
                    },
                )
            }
        }
    }

    data class QueueBuildResult(
        val ok: Boolean,
        val payloadJson: String = "",
        val error: String = "",
        val warnings: List<String> = emptyList(),
        val stepCount: Int = 0,
    )

    private val stateLock = Any()

    @Volatile
    private var cachedState: AndroidUiState = AndroidUiState()

    @Volatile
    private var loadedFromDisk: Boolean = false

    @Volatile
    private var diskPreloadAttempted: Boolean = false

    @Volatile
    private var stateVersion: Long = 0L

    private val saveExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "HoloAAUiStateSave").apply { isDaemon = true }
    }

    fun getCachedState(): AndroidUiState = cachedState

    fun isLoadedFromDisk(): Boolean = loadedFromDisk

    fun getStateVersion(): Long = stateVersion

    /**
     * 在主线程 UI 初始化前同步预加载 `<files_dir>/android_ui_state.json`（不依赖 Python 启动，耗时 <1ms）。
     * 若文件存在且合法，立即填充内存缓存并标记 `loadedFromDisk = true`；若不存在则保留默认态且不写盘。
     */
    fun preloadFromDiskSync(context: Context): AndroidUiState {
        synchronized(stateLock) {
            if (loadedFromDisk) {
                diskPreloadAttempted = true
                return cachedState
            }
            diskPreloadAttempted = true
            val file = File(context.applicationContext.filesDir, "android_ui_state.json")
            if (file.isFile) {
                try {
                    val raw = file.readText(Charsets.UTF_8)
                    val obj = JSONObject(raw)
                    cachedState = AndroidUiState.fromJson(obj)
                    loadedFromDisk = true
                } catch (_: Throwable) {
                }
            }
            return cachedState
        }
    }

    fun normalizeQueueItems(items: List<QueueItem>): List<QueueItem> {
        val seen = LinkedHashSet<String>()
        val result = ArrayList<QueueItem>(ALL_TASK_KEYS.size)
        for (it in items) {
            if (it.taskKey in ALL_TASK_KEYS && seen.add(it.taskKey)) {
                result.add(it)
            }
        }
        val defaults = defaultQueueItems().associateBy { it.taskKey }
        for (key in ALL_TASK_KEYS) {
            if (seen.add(key)) {
                result.add(defaults[key] ?: QueueItem(key, false))
            }
        }
        return result
    }

    fun loadFromBridge(bridge: AndroidHostBridge, fallbackOffsetMs: Double? = null, fallbackNoteSpeed: Double? = null): AndroidUiState {
        val verAtEntry = synchronized(stateLock) {
            if (loadedFromDisk) {
                return cachedState
            }
            stateVersion
        }
        val (loaded, existsOnDisk) = try {
            val raw = bridge.loadUiState()
            val obj = JSONObject(raw)
            if (obj.optBoolean("ok", false) && obj.optBoolean("exists", false)) {
                AndroidUiState.fromJson(obj.optJSONObject("state")) to true
            } else {
                AndroidUiState(
                    offsetMs = fallbackOffsetMs ?: -20.0,
                    noteSpeed = (fallbackNoteSpeed ?: 10.0).coerceIn(1.0, 15.0),
                ) to false
            }
        } catch (_: Throwable) {
            AndroidUiState(
                offsetMs = fallbackOffsetMs ?: -20.0,
                noteSpeed = (fallbackNoteSpeed ?: 10.0).coerceIn(1.0, 15.0),
            ) to false
        }
        val applied = synchronized(stateLock) {
            // 若期间已有磁盘加载或用户实时编辑，绝不用默认值或旧快照回滚用户改动
            if (loadedFromDisk || stateVersion != verAtEntry) {
                return cachedState
            }
            cachedState = loaded
            if (existsOnDisk) {
                loadedFromDisk = true
            }
            diskPreloadAttempted = true
            loaded
        }
        bridge.notifyUiStateChanged()
        return applied
    }

    fun updateState(bridge: AndroidHostBridge, newState: AndroidUiState, notifyListeners: Boolean = true) {
        val normalized = newState.copy(queueItems = normalizeQueueItems(newState.queueItems))
        val allowWrite = synchronized(stateLock) {
            if (!diskPreloadAttempted && !loadedFromDisk) {
                return
            }
            cachedState = normalized
            loadedFromDisk = true
            stateVersion += 1L
            true
        }
        if (!allowWrite) return
        if (notifyListeners) {
            bridge.notifyUiStateChanged()
        }
        val serialized = normalized.toJson().toString()
        saveExecutor.execute {
            if (!diskPreloadAttempted && !loadedFromDisk) {
                return@execute
            }
            try {
                bridge.saveUiState(serialized)
            } catch (_: Throwable) {
            }
        }
    }

    fun toggleQueueItem(bridge: AndroidHostBridge, taskKey: String, enabled: Boolean): AndroidUiState {
        val cur = cachedState
        val updated = cur.queueItems.map { item ->
            if (item.taskKey == taskKey) item.copy(enabled = enabled) else item
        }
        val next = cur.copy(queueItems = normalizeQueueItems(updated))
        updateState(bridge, next)
        return next
    }

    fun moveQueueItem(bridge: AndroidHostBridge, taskKey: String, delta: Int): AndroidUiState {
        val cur = cachedState
        val list = normalizeQueueItems(cur.queueItems).toMutableList()
        val idx = list.indexOfFirst { it.taskKey == taskKey }
        if (idx < 0) return cur
        val target = (idx + delta).coerceIn(0, list.lastIndex)
        if (target == idx) return cur
        val item = list.removeAt(idx)
        list.add(target, item)
        val next = cur.copy(queueItems = list)
        updateState(bridge, next)
        return next
    }

    fun updateOffsetAndSave(bridge: AndroidHostBridge, offsetMs: Double): AndroidUiState {
        val next = cachedState.copy(offsetMs = offsetMs)
        updateState(bridge, next)
        saveExecutor.execute {
            try {
                bridge.updateOffset(offsetMs)
            } catch (_: Throwable) {
            }
        }
        return next
    }

    fun taskDisplayName(taskKey: String): String = when (taskKey) {
        TASK_DAILY -> "一键日常"
        TASK_CLEAR_SOLO -> "单人清体力"
        TASK_MULTI_GRADE -> "多人公开匹配"
        TASK_MULTI_PARTY -> "多人派对房"
        TASK_TARGET_SCORE -> "目标刷分"
        TASK_AP_S -> "自动补 AP/S"
        TASK_BOARD -> "自动点面板"
        TASK_STANDALONE -> "单机打歌"
        else -> taskKey
    }

    private fun shortPlayMethod(pm: String): String = when (pm) {
        "vision" -> "视觉"
        "auto_ticket" -> "AUTO券"
        else -> "看谱"
    }

    fun taskSummary(state: AndroidUiState, taskKey: String, hasSavedBoardPlan: Boolean = true): String = when (taskKey) {
        TASK_DAILY -> {
            val n = state.daily.selectedJobs().size
            "已选 $n/7 项 · 0钻保护"
        }

        TASK_CLEAR_SOLO -> {
            val c = state.clearSolo
            val refill = if (c.lbRefill) " · 道具回体" else ""
            val hum = if (c.playMethod == "chart" && c.humanize.enabled) " · 拟人${c.humanize.count}" else ""
            "${shortPlayMethod(c.playMethod)} · ${c.difficulty.uppercase(Locale.US)} · 能耗${c.lbCost}$refill$hum"
        }

        TASK_MULTI_GRADE -> {
            val c = state.multiGrade
            val pickup = if (c.multiPickup) "Pickup开" else "Pickup关"
            val leader = if (c.multiReselectLeader) " · 切领队" else ""
            "公开匹配 · ${c.difficulty.uppercase(Locale.US)} · $pickup · ${shortPlayMethod(c.playMethod)}$leader"
        }

        TASK_MULTI_PARTY -> {
            val c = state.multiParty
            val pickup = if (c.multiPickup) "Pickup开" else "Pickup关"
            "派对房 · ${c.difficulty.uppercase(Locale.US)} · $pickup · 退房保护"
        }

        TASK_TARGET_SCORE -> {
            val c = state.targetScore
            val scoreStr = if (c.targetScore > 0L) {
                NumberFormat.getIntegerInstance(Locale.US).format(c.targetScore)
            } else {
                "未设目标分"
            }
            "目标 $scoreStr · ${c.difficulty.uppercase(Locale.US)} · ${shortPlayMethod(c.playMethod)}"
        }

        TASK_AP_S -> {
            val c = state.apS
            val tgt = when (c.target) {
                "ap" -> "仅AP"
                "s" -> "仅S"
                else -> "AP+S"
            }
            val diffs = c.difficultiesString().ifEmpty { "未选难度" }.uppercase(Locale.US)
            val runs = if (c.runs > 0) " · 限${c.runs}局" else ""
            "$tgt · $diffs · ${shortPlayMethod(c.playMethod)}$runs"
        }

        TASK_BOARD -> {
            if (!hasSavedBoardPlan) {
                "尚未导入面板方案"
            } else {
                val c = state.board
                val flags = buildList {
                    if (c.fastPath) add("极速")
                    if (c.equipConnectCards) add("连结卡")
                    if (c.reconcile) add("校对")
                    if (c.dryRun) add("预演")
                }.joinToString("·").ifEmpty { "默认" }
                "$flags · 0钻保护"
            }
        }

        TASK_STANDALONE -> {
            val c = state.standalone
            val src = if (c.playMethod == "vision") {
                "纯视觉"
            } else if (c.autoDetect && c.songQuery.isBlank()) {
                "自动识曲"
            } else {
                c.songQuery.ifBlank { "未选曲" }
            }
            "${shortPlayMethod(c.playMethod)} · $src · ${c.difficulty.uppercase(Locale.US)}"
        }

        else -> ""
    }

    private fun applyLbCostToPayload(payload: JSONObject, lbCost: String) {
        when (lbCost) {
            "自动" -> payload.put("lb_auto", true)
            "保持设置" -> payload.put("lb_auto", false)
            else -> {
                payload.put("lb_auto", false)
                val v = lbCost.toIntOrNull()
                if (v != null) {
                    payload.put("lb_cost", v.coerceIn(0, 10))
                }
            }
        }
    }

    fun buildTaskQueuePayloadJson(state: AndroidUiState, hasSavedBoardPlan: Boolean): QueueBuildResult {
        val enabledItems = normalizeQueueItems(state.queueItems).filter { it.enabled }
        if (enabledItems.isEmpty()) {
            return QueueBuildResult(ok = false, error = "请至少勾选 1 个任务再开始执行")
        }

        val warnings = mutableListOf<String>()
        val steps = JSONArray()

        for (item in enabledItems) {
            when (item.taskKey) {
                TASK_DAILY -> {
                    val jobs = state.daily.selectedJobs()
                    if (jobs.isEmpty()) {
                        return QueueBuildResult(ok = false, error = "一键日常：请至少勾选 1 项日常子任务")
                    }
                    val arr = JSONArray()
                    jobs.forEach { arr.put(it) }
                    steps.put(
                        JSONObject().apply {
                            put("mode", "daily")
                            put("daily_jobs", arr)
                        },
                    )
                }

                TASK_CLEAR_SOLO -> {
                    val c = state.clearSolo
                    var effLb = c.lbCost
                    if (c.clearBoost && effLb == "0") {
                        effLb = "自动"
                        warnings.add("单人清体力模式检测到能耗为 0，已自动切换为「自动」")
                    }
                    val step = JSONObject().apply {
                        put("mode", "clear_solo")
                        put("play_method", c.playMethod)
                        put("difficulty", c.difficulty)
                        put("song_mode", c.songMode)
                        put("song", c.song.trim())
                        put("song_list", c.songList.trim())
                        put("runs", c.runs.coerceAtLeast(0))
                        put("clear_boost", c.clearBoost)
                        put("lb_refill", c.lbRefill)
                        put("lb_refill_limit", c.lbRefillLimit.coerceAtLeast(0))
                        put("target_event_pt", c.targetEventPt.coerceAtLeast(0L))
                        put("target_event_badges", c.targetEventBadges.coerceAtLeast(0L))
                    }
                    applyLbCostToPayload(step, effLb)
                    c.humanize.applyToStepPayload(step, isChart = c.playMethod == "chart")
                    steps.put(step)
                }

                TASK_MULTI_GRADE -> {
                    val c = state.multiGrade
                    var effLb = c.lbCost
                    if (c.clearBoost && effLb == "0") {
                        effLb = "自动"
                        warnings.add("多人公开匹配开启了清完体力即停但能耗为 0，已自动切换为「自动」")
                    }
                    val step = JSONObject().apply {
                        put("mode", "multi_grade")
                        put("play_method", c.playMethod)
                        put("difficulty", c.difficulty)
                        put("song_mode", c.songMode)
                        put("song", c.song.trim())
                        put("song_list", c.songList.trim())
                        put("runs", c.runs.coerceAtLeast(0))
                        put("clear_boost", c.clearBoost)
                        put("multi_pickup", c.multiPickup)
                        put("multi_reselect_leader", c.multiReselectLeader)
                        put("lb_refill", c.lbRefill)
                        put("lb_refill_limit", c.lbRefillLimit.coerceAtLeast(0))
                        put("target_event_pt", c.targetEventPt.coerceAtLeast(0L))
                        put("target_event_badges", c.targetEventBadges.coerceAtLeast(0L))
                    }
                    applyLbCostToPayload(step, effLb)
                    c.humanize.applyToStepPayload(step, isChart = c.playMethod == "chart")
                    steps.put(step)
                }

                TASK_MULTI_PARTY -> {
                    val c = state.multiParty
                    val step = JSONObject().apply {
                        put("mode", "multi_party")
                        put("play_method", c.playMethod)
                        put("difficulty", c.difficulty)
                        put("song_mode", c.songMode)
                        put("song", c.song.trim())
                        put("song_list", c.songList.trim())
                        put("runs", c.runs.coerceAtLeast(0))
                        put("clear_boost", c.clearBoost)
                        put("multi_pickup", c.multiPickup)
                        put("multi_reselect_leader", c.multiReselectLeader)
                        put("lb_refill", c.lbRefill)
                        put("lb_refill_limit", c.lbRefillLimit.coerceAtLeast(0))
                        put("target_event_pt", c.targetEventPt.coerceAtLeast(0L))
                        put("target_event_badges", c.targetEventBadges.coerceAtLeast(0L))
                    }
                    applyLbCostToPayload(step, c.lbCost)
                    c.humanize.applyToStepPayload(step, isChart = c.playMethod == "chart")
                    steps.put(step)
                }

                TASK_TARGET_SCORE -> {
                    val c = state.targetScore
                    if (c.targetScore <= 0L) {
                        return QueueBuildResult(ok = false, error = "目标刷分：请先在详细设置中填写大于 0 的目标分数")
                    }
                    val step = JSONObject().apply {
                        put("mode", "target_score")
                        put("target_score", c.targetScore)
                        put("play_method", c.playMethod)
                        put("difficulty", c.difficulty)
                        put("song_mode", c.songMode)
                        put("song", c.song.trim())
                        put("song_list", c.songList.trim())
                        put("runs", c.runs.coerceAtLeast(0))
                        put("clear_boost", false)
                        put("lb_refill", c.lbRefill)
                        put("lb_refill_limit", c.lbRefillLimit.coerceAtLeast(0))
                    }
                    applyLbCostToPayload(step, c.lbCost)
                    c.humanize.applyToStepPayload(step, isChart = c.playMethod == "chart")
                    steps.put(step)
                }

                TASK_AP_S -> {
                    val c = state.apS
                    val diffs = c.difficultiesString()
                    if (diffs.isBlank()) {
                        return QueueBuildResult(ok = false, error = "自动补 AP/S：请至少勾选 1 个目标难度")
                    }
                    val step = JSONObject().apply {
                        put("mode", "ap_s")
                        put("ap_s_target", c.target)
                        put("play_method", c.playMethod)
                        put("ap_s_difficulties", diffs)
                        put("ap_s_max_retries", c.maxRetries.coerceAtLeast(1))
                        put("runs", c.runs.coerceAtLeast(0))
                        put("ap_s_use_filter", c.useFilter)
                        put("lb_refill", c.lbRefill)
                        put("lb_refill_limit", c.lbRefillLimit.coerceAtLeast(0))
                    }
                    applyLbCostToPayload(step, c.lbCost)
                    c.humanize.applyToStepPayload(step, isChart = c.playMethod == "chart")
                    steps.put(step)
                }

                TASK_BOARD -> {
                    if (!hasSavedBoardPlan) {
                        return QueueBuildResult(
                            ok = false,
                            error = "自动点面板：尚未导入面板方案，请先在详细设置中抓取或从剪贴板导入 JSON",
                        )
                    }
                    val c = state.board
                    steps.put(
                        JSONObject().apply {
                            put("mode", "board")
                            put("fast_path", c.fastPath)
                            put("equip_connect_cards", c.equipConnectCards)
                            put("skip_if_matched", c.skipIfMatched)
                            put("reconcile", c.reconcile)
                            put("dry_run", c.dryRun)
                        },
                    )
                }

                TASK_STANDALONE -> {
                    val c = state.standalone
                    if (c.playMethod == "chart" && !c.autoDetect && c.songQuery.isBlank()) {
                        return QueueBuildResult(
                            ok = false,
                            error = "单机打歌：看谱模式下请先选择曲目或开启「自动识曲」",
                        )
                    }
                    val step = JSONObject().apply {
                        put("mode", "standalone")
                        put("play_method", c.playMethod)
                        put("song_query", c.songQuery.trim())
                        put("auto_detect", c.autoDetect)
                        put("difficulty", c.difficulty)
                        put("loop_mode", c.loopMode)
                        put("no_life_guard", c.noLifeGuard)
                        put("wait_for_hud", true)
                    }
                    c.humanize.applyToStepPayload(step, isChart = c.playMethod == "chart")
                    steps.put(step)
                }
            }
        }

        val root = JSONObject().apply {
            put("continue_on_error", state.continueOnError)
            put("offset_ms", state.offsetMs)
            put("vision_offset_ms", state.visionOffsetMs)
            put("note_speed", state.noteSpeed.coerceIn(1.0, 15.0))
            put("notify_channel", state.notifyChannel)
            put("notify_target", state.notifyTarget)
            put("notify_events", state.notifyEventsString())
            put("tasks", steps)
        }
        return QueueBuildResult(
            ok = true,
            payloadJson = root.toString(),
            warnings = warnings,
            stepCount = steps.length(),
        )
    }
}
