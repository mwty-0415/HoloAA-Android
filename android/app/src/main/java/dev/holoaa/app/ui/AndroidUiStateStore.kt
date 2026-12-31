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
 * 移动端全量配置、10 项串联任务队列与独立小工具共享状态仓库。
 *
 * - 供 MainActivity（4 分页）与 FloatingControlService（清爽常驻悬浮窗）共同读写；
 * - 兼容多配置方案（Profiles）：`preloadFromDiskSync` 先读 `<files_dir>/profiles.json` 的活跃方案，
 *   通过 `^p_[0-9A-Za-z_]+$` + `canonicalFile` 路径防穿越校验加载对应方案的 `android_ui_state.json`；
 * - 严格守卫 0 钻石红线与推送凭据脱敏。
 */
object AndroidUiStateStore {

    // 11 项连续串联任务队列（与 PC 端任务队列对齐，含拼配厨房刷自动券）
    const val TASK_START_GAME = "start_game"
    const val TASK_DAILY = "daily"
    const val TASK_CLEAR_SOLO = "clear_solo"
    const val TASK_MULTI_GRADE = "multi_grade"
    const val TASK_MULTI_PARTY = "multi_party"
    const val TASK_TARGET_SCORE = "target_score"
    const val TASK_AP_S = "ap_s"
    const val TASK_HIGH_LOW = "high_low"
    const val TASK_FISHING = "fishing"
    const val TASK_PUKA_FIGHT = "puka_fight"
    const val TASK_COOKING = "cooking"

    // 独立小工具（归入「小工具」分页与悬浮窗快捷区，不混入串联队列）
    const val TASK_BOARD = "board"
    const val TASK_STANDALONE = "standalone"

    val QUEUE_TASK_KEYS: List<String> = listOf(
        TASK_START_GAME,
        TASK_DAILY,
        TASK_CLEAR_SOLO,
        TASK_MULTI_GRADE,
        TASK_MULTI_PARTY,
        TASK_TARGET_SCORE,
        TASK_AP_S,
        TASK_HIGH_LOW,
        TASK_FISHING,
        TASK_PUKA_FIGHT,
        TASK_COOKING,
    )

    val ALL_TASK_KEYS: List<String> = QUEUE_TASK_KEYS + listOf(TASK_BOARD, TASK_STANDALONE)

    private val VALID_PROFILE_ID_REGEX = Regex("^p_[0-9A-Za-z_]+$")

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

    val HIGH_LOW_STRATEGY_VALUES: List<String> = listOf("phased", "legacy")
    val HIGH_LOW_STRATEGY_LABELS: List<String> = listOf("三阶段翻倍策略 (phased，推荐)", "稳健普通策略 (legacy)")

    val COOKING_MODE_VALUES: List<String> = listOf("burst", "full")
    val COOKING_MODE_LABELS: List<String> = listOf("1轮爆槽刷自动券（推荐）", "完整料理模式")

    val COOKING_POINT_MODEL_VALUES: List<String> = listOf("resnet18", "resnet101")
    val COOKING_POINT_MODEL_LABELS: List<String> = listOf("轻量极速 (ResNet18，手机推荐)", "高精度标准 (ResNet101)")

    val PUKA_DIFF_VALUES: List<String> = listOf("auto", "easy", "normal", "hard")
    val PUKA_DIFF_LABELS: List<String> = listOf("自动 (auto)", "简单 (easy)", "普通 (normal)", "困难 (hard)")

    val PUKA_BOARD_SIZE_VALUES: List<String> = listOf("auto", "3x4", "4x4")
    val PUKA_BOARD_SIZE_LABELS: List<String> = listOf("自动识别 (auto)", "3×4 棋盘", "4×4 棋盘")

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

    data class StartGameConfig(
        val packageName: String = "",
        val timeoutS: Int = 90,
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("package", packageName)
            put("timeout_s", timeoutS.coerceIn(10, 300))
        }

        companion object {
            fun fromJson(obj: JSONObject?): StartGameConfig {
                if (obj == null) return StartGameConfig()
                return StartGameConfig(
                    packageName = obj.optString("package", "").trim(),
                    timeoutS = obj.optInt("timeout_s", 90).coerceIn(10, 300),
                )
            }
        }
    }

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

    data class HighLowConfig(
        val strategy: String = "phased",
        val maxCoins: Int = 20000,
        val maxGames: Int = 0,
        val maxSeconds: Int = 0,
        val autoNav: Boolean = true,
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("strategy", strategy)
            put("max_coins", maxCoins.coerceAtLeast(0))
            put("max_games", maxGames.coerceAtLeast(0))
            put("max_seconds", maxSeconds.coerceAtLeast(0))
            put("auto_nav", autoNav)
        }

        companion object {
            fun fromJson(obj: JSONObject?): HighLowConfig {
                if (obj == null) return HighLowConfig()
                val raw = obj.optString("strategy", "phased").trim().lowercase(Locale.US)
                val normalized = when (raw) {
                    "phased" -> "phased"
                    "legacy", "balanced", "aggressive", "conservative" -> "legacy"
                    else -> "phased"
                }
                return HighLowConfig(
                    strategy = normalized,
                    maxCoins = obj.optInt("max_coins", 20000).coerceAtLeast(0),
                    maxGames = obj.optInt("max_games", 0).coerceAtLeast(0),
                    maxSeconds = obj.optInt("max_seconds", 0).coerceAtLeast(0),
                    autoNav = obj.optBoolean("auto_nav", true),
                )
            }
        }
    }

    data class CookingConfig(
        val burstAfterDish: Boolean = true,
        val zeroStamina: Boolean = true,
        val pointModel: String = "resnet18",
        val targetGames: Int = 0,
        val targetTickets: Int = 0,
        val maxSeconds: Int = 0,
        val autoNav: Boolean = true,
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("burst_after_dish", burstAfterDish)
            put("zero_stamina", zeroStamina)
            put("point_model", pointModel)
            put("target_games", targetGames.coerceAtLeast(0))
            put("target_tickets", targetTickets.coerceAtLeast(0))
            put("max_seconds", maxSeconds.coerceAtLeast(0))
            put("auto_nav", autoNav)
        }

        companion object {
            fun fromJson(obj: JSONObject?): CookingConfig {
                if (obj == null) return CookingConfig()
                val pm = obj.optString("point_model", "resnet18").trim().lowercase(Locale.US)
                return CookingConfig(
                    burstAfterDish = obj.optBoolean("burst_after_dish", true),
                    zeroStamina = obj.optBoolean("zero_stamina", true),
                    pointModel = if (pm in COOKING_POINT_MODEL_VALUES) pm else "resnet18",
                    targetGames = obj.optInt("target_games", 0).coerceAtLeast(0),
                    targetTickets = obj.optInt("target_tickets", 0).coerceAtLeast(0),
                    maxSeconds = obj.optInt("max_seconds", 0).coerceAtLeast(0),
                    autoNav = obj.optBoolean("auto_nav", true),
                )
            }
        }
    }

    data class FishingConfig(
        val targetCatches: Int = 0,
        val targetStreak: Int = 0,
        val maxSeconds: Int = 0,
        val once: Boolean = false,
        val autoNav: Boolean = true,
        val lead: Double = 0.20,
        val fps: Int = 30,
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("target_catches", targetCatches.coerceAtLeast(0))
            put("target_streak", targetStreak.coerceAtLeast(0))
            put("max_seconds", maxSeconds.coerceAtLeast(0))
            put("once", once)
            put("auto_nav", autoNav)
            put("lead", lead.coerceIn(0.0, 0.8))
            put("fps", fps.coerceIn(10, 60))
        }

        companion object {
            fun fromJson(obj: JSONObject?): FishingConfig {
                if (obj == null) return FishingConfig()
                return FishingConfig(
                    targetCatches = obj.optInt("target_catches", 0).coerceAtLeast(0),
                    targetStreak = obj.optInt("target_streak", 0).coerceAtLeast(0),
                    maxSeconds = obj.optInt("max_seconds", 0).coerceAtLeast(0),
                    once = obj.optBoolean("once", false),
                    autoNav = obj.optBoolean("auto_nav", true),
                    lead = obj.optDouble("lead", 0.20).coerceIn(0.0, 0.8),
                    fps = obj.optInt("fps", 30).coerceIn(10, 60),
                )
            }
        }
    }

    data class PukaFightConfig(
        val difficulty: String = "auto",
        val boardSize: String = "auto",
        val targetGames: Int = 0,
        val targetWins: Int = 0,
        val maxSeconds: Int = 0,
        val moveDelay: Double = 0.35,
        val once: Boolean = false,
        val autoNav: Boolean = true,
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("difficulty", difficulty)
            put("board_size", boardSize)
            put("target_games", targetGames.coerceAtLeast(0))
            put("target_wins", targetWins.coerceAtLeast(0))
            put("max_seconds", maxSeconds.coerceAtLeast(0))
            put("move_delay", moveDelay.coerceIn(0.05, 3.0))
            put("once", once)
            put("auto_nav", autoNav)
        }

        companion object {
            fun fromJson(obj: JSONObject?): PukaFightConfig {
                if (obj == null) return PukaFightConfig()
                val diff = obj.optString("difficulty", "auto").lowercase(Locale.US)
                val sz = obj.optString("board_size", "auto").lowercase(Locale.US).replace("×", "x")
                return PukaFightConfig(
                    difficulty = if (diff in PUKA_DIFF_VALUES) diff else "auto",
                    boardSize = if (sz in PUKA_BOARD_SIZE_VALUES) sz else "auto",
                    targetGames = obj.optInt("target_games", 0).coerceAtLeast(0),
                    targetWins = obj.optInt("target_wins", 0).coerceAtLeast(0),
                    maxSeconds = obj.optInt("max_seconds", 0).coerceAtLeast(0),
                    moveDelay = obj.optDouble("move_delay", 0.35).coerceIn(0.05, 3.0),
                    once = obj.optBoolean("once", false),
                    autoNav = obj.optBoolean("auto_nav", true),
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
        QueueItem(TASK_START_GAME, false),
        QueueItem(TASK_DAILY, true),
        QueueItem(TASK_CLEAR_SOLO, true),
        QueueItem(TASK_MULTI_GRADE, false),
        QueueItem(TASK_MULTI_PARTY, false),
        QueueItem(TASK_TARGET_SCORE, false),
        QueueItem(TASK_AP_S, false),
        QueueItem(TASK_HIGH_LOW, false),
        QueueItem(TASK_FISHING, false),
        QueueItem(TASK_PUKA_FIGHT, false),
        QueueItem(TASK_COOKING, false),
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
        val startGame: StartGameConfig = StartGameConfig(),
        val daily: DailyConfig = DailyConfig(),
        val clearSolo: LiveTaskConfig = defaultClearSolo(),
        val multiGrade: LiveTaskConfig = defaultMultiGrade(),
        val multiParty: LiveTaskConfig = defaultMultiParty(),
        val targetScore: LiveTaskConfig = defaultTargetScore(),
        val apS: ApSConfig = ApSConfig(),
        val highLow: HighLowConfig = HighLowConfig(),
        val fishing: FishingConfig = FishingConfig(),
        val pukaFight: PukaFightConfig = PukaFightConfig(),
        val cooking: CookingConfig = CookingConfig(),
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
            put("schema_version", 3)
            put("offset_ms", offsetMs)
            put("vision_offset_ms", visionOffsetMs)
            put("note_speed", noteSpeed.coerceIn(1.0, 15.0))
            put("continue_on_error", continueOnError)
            // 顶层保留 notify_* 字段，与 Python android_entry.py 自动同步
            put("notify_channel", notifyChannel)
            put("notify_target", notifyTarget)
            put("notify_events", notifyEventsString())
            put(TASK_START_GAME, startGame.toJson())
            put(TASK_DAILY, daily.toJson())
            put(TASK_CLEAR_SOLO, clearSolo.toJson())
            put(TASK_MULTI_GRADE, multiGrade.toJson())
            put(TASK_MULTI_PARTY, multiParty.toJson())
            put(TASK_TARGET_SCORE, targetScore.toJson())
            put(TASK_AP_S, apS.toJson())
            put(TASK_HIGH_LOW, highLow.toJson())
            put(TASK_FISHING, fishing.toJson())
            put(TASK_PUKA_FIGHT, pukaFight.toJson())
            put(TASK_COOKING, cooking.toJson())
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

                val parsedQueue = mutableListOf<QueueItem>()
                val qArr = obj.optJSONArray("queue_items")
                if (qArr != null) {
                    for (i in 0 until qArr.length()) {
                        val item = qArr.optJSONObject(i) ?: continue
                        val key = item.optString("task_key", "").trim().lowercase(Locale.US)
                        if (key in QUEUE_TASK_KEYS) {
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
                    startGame = StartGameConfig.fromJson(obj.optJSONObject(TASK_START_GAME)),
                    daily = DailyConfig.fromJson(obj.optJSONObject(TASK_DAILY)),
                    clearSolo = LiveTaskConfig.fromJson(obj.optJSONObject(TASK_CLEAR_SOLO), defaultClearSolo()),
                    multiGrade = LiveTaskConfig.fromJson(obj.optJSONObject(TASK_MULTI_GRADE), defaultMultiGrade()),
                    multiParty = LiveTaskConfig.fromJson(obj.optJSONObject(TASK_MULTI_PARTY), defaultMultiParty()),
                    targetScore = LiveTaskConfig.fromJson(obj.optJSONObject(TASK_TARGET_SCORE), defaultTargetScore()),
                    apS = ApSConfig.fromJson(obj.optJSONObject(TASK_AP_S)),
                    highLow = HighLowConfig.fromJson(obj.optJSONObject(TASK_HIGH_LOW)),
                    fishing = FishingConfig.fromJson(obj.optJSONObject(TASK_FISHING)),
                    pukaFight = PukaFightConfig.fromJson(obj.optJSONObject(TASK_PUKA_FIGHT)),
                    cooking = CookingConfig.fromJson(obj.optJSONObject(TASK_COOKING)),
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
     * 解析当前激活配置方案对应的 `android_ui_state.json` 文件路径（含路径防穿越校验）。
     */
    fun resolveActiveProfileStateFile(context: Context): File {
        val filesDir = context.applicationContext.filesDir
        val defaultFile = File(filesDir, "android_ui_state.json")
        val profilesIndex = File(filesDir, "profiles.json")
        if (!profilesIndex.isFile) {
            return defaultFile
        }
        return try {
            val obj = JSONObject(profilesIndex.readText(Charsets.UTF_8))
            val activeId = obj.optString("active", "").trim()
                .ifBlank { obj.optString("active_id", "").trim() }
            if (activeId.isBlank() || activeId == "default" || !VALID_PROFILE_ID_REGEX.matches(activeId)) {
                defaultFile
            } else {
                val profilesRoot = File(filesDir, "profiles").canonicalFile
                val candidate = File(File(profilesRoot, activeId), "android_ui_state.json").canonicalFile
                val prefix = profilesRoot.path + File.separator
                if (candidate.path.startsWith(prefix)) candidate else defaultFile
            }
        } catch (_: Throwable) {
            defaultFile
        }
    }

    /**
     * 主线程 UI 初始化前同步预加载当前活跃方案的 `android_ui_state.json`（耗时 <1ms，无需等待 Python）。
     * 若文件存在且合法则立即加载并标记 `loadedFromDisk = true`；若不存在保持默认且不覆写磁盘。
     */
    fun preloadFromDiskSync(context: Context): AndroidUiState {
        synchronized(stateLock) {
            if (loadedFromDisk) {
                diskPreloadAttempted = true
                return cachedState
            }
            diskPreloadAttempted = true
            val file = resolveActiveProfileStateFile(context)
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
        val result = ArrayList<QueueItem>(QUEUE_TASK_KEYS.size)
        for (it in items) {
            if (it.taskKey in QUEUE_TASK_KEYS && seen.add(it.taskKey)) {
                result.add(it)
            }
        }
        val defaults = defaultQueueItems().associateBy { it.taskKey }
        for (key in QUEUE_TASK_KEYS) {
            if (seen.add(key)) {
                result.add(defaults[key] ?: QueueItem(key, false))
            }
        }
        return result
    }

    fun loadFromBridge(
        bridge: AndroidHostBridge,
        fallbackOffsetMs: Double? = null,
        fallbackNoteSpeed: Double? = null,
    ): AndroidUiState {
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

    /**
     * 切换配置方案后强制重载内存态并通知主界面与悬浮窗热刷新。
     */
    fun reloadAfterProfileSwitch(
        bridge: AndroidHostBridge,
        uiStateJsonObj: JSONObject?,
        fallbackOffsetMs: Double? = null,
        fallbackNoteSpeed: Double? = null,
    ): AndroidUiState {
        val next = if (uiStateJsonObj != null && uiStateJsonObj.length() > 0) {
            AndroidUiState.fromJson(uiStateJsonObj)
        } else {
            AndroidUiState(
                offsetMs = fallbackOffsetMs ?: -20.0,
                noteSpeed = (fallbackNoteSpeed ?: 10.0).coerceIn(1.0, 15.0),
            )
        }
        val normalized = next.copy(queueItems = normalizeQueueItems(next.queueItems))
        synchronized(stateLock) {
            cachedState = normalized
            loadedFromDisk = true
            diskPreloadAttempted = true
            stateVersion += 1L
        }
        bridge.notifyUiStateChanged()
        return normalized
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

    /**
     * 启动前权限防呆检查（主界面与悬浮窗共用）：
     * 未授权屏幕共享截帧或未授权 Shizuku 时返回明确中文提示并阻止空跑。
     */
    fun checkStartPrerequisites(bridge: AndroidHostBridge, isCaptureRunning: Boolean): String? {
        if (!isCaptureRunning) {
            return "尚未开启屏幕共享截帧，请先回主界面「设置」点「授权截屏」"
        }
        if (!bridge.touchClient.hasPermission()) {
            return "Shizuku 尚未授权，请先在主界面「设置」完成 Shizuku 授权"
        }
        return null
    }

    fun taskDisplayName(taskKey: String): String = when (taskKey) {
        TASK_START_GAME -> "启动游戏"
        TASK_DAILY -> "一键日常"
        TASK_CLEAR_SOLO -> "单人清体力"
        TASK_MULTI_GRADE -> "多人公开匹配"
        TASK_MULTI_PARTY -> "多人派对房"
        TASK_TARGET_SCORE -> "目标刷分"
        TASK_AP_S -> "自动补 AP/S"
        TASK_HIGH_LOW -> "猜高低"
        TASK_FISHING -> "自动钓鱼"
        TASK_PUKA_FIGHT -> "浮排大战"
        TASK_COOKING -> "拼配厨房（刷自动券）"
        TASK_BOARD -> "自动点面板"
        TASK_STANDALONE -> "独立打歌"
        else -> taskKey
    }

    private fun shortPlayMethod(pm: String): String = when (pm) {
        "vision" -> "视觉"
        "auto_ticket" -> "AUTO券"
        else -> "看谱"
    }

    fun taskSummary(state: AndroidUiState, taskKey: String, hasSavedBoardPlan: Boolean = true): String = when (taskKey) {
        TASK_START_GAME -> {
            val pkg = state.startGame.packageName.ifBlank { "默认包名" }
            "拉起 $pkg · 超时 ${state.startGame.timeoutS}s"
        }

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

        TASK_HIGH_LOW -> {
            val c = state.highLow
            val stLabel = if (c.strategy == "legacy") "稳健普通" else "三阶段"
            val cap = if (c.maxCoins > 0) "止盈${c.maxCoins}" else "不限币"
            "$stLabel · $cap · 0钻保护"
        }

        TASK_FISHING -> {
            val c = state.fishing
            val tgt = when {
                c.once -> "单次"
                c.targetCatches > 0 -> "目标${c.targetCatches}条"
                else -> "持续钓"
            }
            String.format(Locale.US, "%s · 前瞻%.2fs · %dfps", tgt, c.lead, c.fps)
        }

        TASK_PUKA_FIGHT -> {
            val c = state.pukaFight
            val sz = if (c.boardSize == "auto") "自动棋盘" else c.boardSize.uppercase(Locale.US)
            val tgt = when {
                c.once -> "单局"
                c.targetWins > 0 -> "胜${c.targetWins}场"
                c.targetGames > 0 -> "${c.targetGames}局"
                else -> "持续对战"
            }
            "$sz · $tgt · 0钻保护"
        }

        TASK_COOKING -> {
            val c = state.cooking
            val modeLbl = if (c.burstAfterDish) "1轮爆槽刷券" else "完整料理"
            val stam = if (c.zeroStamina) "0体" else "当前体"
            val tgt = when {
                c.targetTickets > 0 -> " · 目标${c.targetTickets}券"
                c.targetGames > 0 -> " · ${c.targetGames}局"
                else -> ""
            }
            "$modeLbl · $stam · ${c.pointModel}$tgt"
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

    private fun wrapQueueRoot(state: AndroidUiState, steps: JSONArray): String {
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
        return root.toString()
    }

    fun buildStandaloneStepQueueJson(state: AndroidUiState): QueueBuildResult {
        val c = state.standalone
        if (c.playMethod == "chart" && !c.autoDetect && c.songQuery.isBlank()) {
            return QueueBuildResult(
                ok = false,
                error = "独立打歌：看谱模式下请先选择曲目或开启「自动识曲」",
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
        val steps = JSONArray().put(step)
        return QueueBuildResult(ok = true, payloadJson = wrapQueueRoot(state, steps), stepCount = 1)
    }

    fun buildBoardStepQueueJson(state: AndroidUiState, hasSavedBoardPlan: Boolean): QueueBuildResult {
        if (!hasSavedBoardPlan) {
            return QueueBuildResult(
                ok = false,
                error = "自动点面板：尚未导入面板方案，请先在「小工具」页面抓取或从剪贴板导入 JSON",
            )
        }
        val c = state.board
        val step = JSONObject().apply {
            put("mode", "board")
            put("fast_path", c.fastPath)
            put("equip_connect_cards", c.equipConnectCards)
            put("skip_if_matched", c.skipIfMatched)
            put("reconcile", c.reconcile)
            put("dry_run", c.dryRun)
        }
        val steps = JSONArray().put(step)
        return QueueBuildResult(ok = true, payloadJson = wrapQueueRoot(state, steps), stepCount = 1)
    }

    fun buildTaskQueuePayloadJson(state: AndroidUiState, hasSavedBoardPlan: Boolean = true): QueueBuildResult {
        val enabledItems = normalizeQueueItems(state.queueItems).filter { it.enabled }
        if (enabledItems.isEmpty()) {
            return QueueBuildResult(ok = false, error = "请至少勾选 1 个队列任务再开始执行")
        }

        val warnings = mutableListOf<String>()
        val steps = JSONArray()

        for (item in enabledItems) {
            when (item.taskKey) {
                TASK_START_GAME -> {
                    val c = state.startGame
                    steps.put(
                        JSONObject().apply {
                            put("mode", "start_game")
                            if (c.packageName.isNotBlank()) {
                                put("package", c.packageName.trim())
                            }
                            put("timeout_s", c.timeoutS.coerceIn(10, 300))
                        },
                    )
                }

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
                        return QueueBuildResult(ok = false, error = "目标刷分：请先点「⚙ 配置」填写大于 0 的目标分数")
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

                TASK_HIGH_LOW -> {
                    val c = state.highLow
                    steps.put(
                        JSONObject().apply {
                            put("mode", "high_low")
                            put("strategy", c.strategy)
                            put("max_coins", c.maxCoins.coerceAtLeast(0))
                            put("max_games", c.maxGames.coerceAtLeast(0))
                            put("max_seconds", c.maxSeconds.coerceAtLeast(0))
                            put("auto_nav", c.autoNav)
                        },
                    )
                }

                TASK_FISHING -> {
                    val c = state.fishing
                    steps.put(
                        JSONObject().apply {
                            put("mode", "fishing")
                            put("target_catches", c.targetCatches.coerceAtLeast(0))
                            put("target_streak", c.targetStreak.coerceAtLeast(0))
                            put("max_seconds", c.maxSeconds.coerceAtLeast(0))
                            put("once", c.once)
                            put("auto_nav", c.autoNav)
                            put("lead", c.lead.coerceIn(0.0, 0.8))
                            put("fps", c.fps.coerceIn(10, 60))
                        },
                    )
                }

                TASK_PUKA_FIGHT -> {
                    val c = state.pukaFight
                    steps.put(
                        JSONObject().apply {
                            put("mode", "puka_fight")
                            put("difficulty", c.difficulty)
                            put("board_size", c.boardSize)
                            put("target_games", c.targetGames.coerceAtLeast(0))
                            put("target_wins", c.targetWins.coerceAtLeast(0))
                            put("max_seconds", c.maxSeconds.coerceAtLeast(0))
                            put("move_delay", c.moveDelay.coerceIn(0.05, 3.0))
                            put("once", c.once)
                            put("auto_nav", c.autoNav)
                        },
                    )
                }

                TASK_COOKING -> {
                    val c = state.cooking
                    steps.put(
                        JSONObject().apply {
                            put("mode", "cooking")
                            put("burst_after_dish", c.burstAfterDish)
                            put("zero_stamina", c.zeroStamina)
                            put("point_model", c.pointModel)
                            put("target_games", c.targetGames.coerceAtLeast(0))
                            put("target_tickets", c.targetTickets.coerceAtLeast(0))
                            put("max_seconds", c.maxSeconds.coerceAtLeast(0))
                            put("auto_nav", c.autoNav)
                            put("auto_download_models", true)
                        },
                    )
                }

                TASK_BOARD -> {
                    val b = buildBoardStepQueueJson(state, hasSavedBoardPlan)
                    if (!b.ok) return b
                    val arr = JSONObject(b.payloadJson).getJSONArray("tasks")
                    steps.put(arr.getJSONObject(0))
                }

                TASK_STANDALONE -> {
                    val s = buildStandaloneStepQueueJson(state)
                    if (!s.ok) return s
                    val arr = JSONObject(s.payloadJson).getJSONArray("tasks")
                    steps.put(arr.getJSONObject(0))
                }
            }
        }

        return QueueBuildResult(
            ok = true,
            payloadJson = wrapQueueRoot(state, steps),
            warnings = warnings,
            stepCount = steps.length(),
        )
    }
}
