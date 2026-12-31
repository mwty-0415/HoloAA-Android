package dev.holoaa.app.ui

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.text.Editable
import android.text.TextWatcher
import android.view.LayoutInflater
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.EditText
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import dev.holoaa.app.bridge.AndroidHostBridge
import dev.holoaa.app.databinding.DialogConfigApsBinding
import dev.holoaa.app.databinding.DialogConfigDailyBinding
import dev.holoaa.app.databinding.DialogConfigMinigameBinding
import dev.holoaa.app.databinding.ViewHumanizeSectionBinding
import dev.holoaa.app.databinding.ViewLiveTaskSectionBinding
import org.json.JSONObject
import java.util.Locale
import java.util.concurrent.Executors

/**
 * 10 项队列任务的独立全量配置对话框助手：
 * - 彻底把繁复的任务表单从首页抽离为按需弹出的宽敞可滚动对话框；
 * - 对话框内任意开关/下拉/输入改动均实时持久化至 AndroidUiStateStore 并同步悬浮窗。
 */
object TaskConfigDialogHelper {

    private val bgExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "HoloAATaskDialogBg").apply { isDaemon = true }
    }
    private val mainHandler = Handler(Looper.getMainLooper())

    fun showTaskConfigDialog(
        context: Context,
        bridge: AndroidHostBridge,
        taskKey: String,
        songLabels: List<String>,
        songLabelToQuery: Map<String, String>,
    ) {
        val inflater = LayoutInflater.from(context)
        val title = "${AndroidUiStateStore.taskDisplayName(taskKey)} · 参数配置"
        val bodyView: View = when (taskKey) {
            AndroidUiStateStore.TASK_DAILY -> buildDailyView(inflater, bridge)
            AndroidUiStateStore.TASK_CLEAR_SOLO -> buildLiveTaskView(
                context = context,
                inflater = inflater,
                bridge = bridge,
                taskKey = taskKey,
                hint = "单人清体力：支持看谱 / 视觉 / AUTO券、歌单轮询、活动停止目标与 0 钻石道具回体",
                showTargetScore = false,
                showMultiOptions = false,
                showEventTargets = true,
                showClearBoost = true,
                enforceNonZeroWhenClearBoost = true,
                songLabels = songLabels,
                songLabelToQuery = songLabelToQuery,
            )

            AndroidUiStateStore.TASK_MULTI_GRADE -> buildLiveTaskView(
                context = context,
                inflater = inflater,
                bridge = bridge,
                taskKey = taskKey,
                hint = "多人公开匹配（GRADE）：默认开启 Pickup 加成曲；切领队默认关闭",
                showTargetScore = false,
                showMultiOptions = true,
                showEventTargets = true,
                showClearBoost = true,
                enforceNonZeroWhenClearBoost = true,
                songLabels = songLabels,
                songLabelToQuery = songLabelToQuery,
            )

            AndroidUiStateStore.TASK_MULTI_PARTY -> buildLiveTaskView(
                context = context,
                inflater = inflater,
                bridge = bridge,
                taskKey = taskKey,
                hint = "多人派对房（PARTY）：默认 0 能耗、含退房保护、Pickup 默认开启",
                showTargetScore = false,
                showMultiOptions = true,
                showEventTargets = true,
                showClearBoost = true,
                enforceNonZeroWhenClearBoost = false,
                songLabels = songLabels,
                songLabelToQuery = songLabelToQuery,
            )

            AndroidUiStateStore.TASK_TARGET_SCORE -> buildLiveTaskView(
                context = context,
                inflater = inflater,
                bridge = bridge,
                taskKey = taskKey,
                hint = "目标刷分：单人达到目标分数后自动停止，默认 0 能耗",
                showTargetScore = true,
                showMultiOptions = false,
                showEventTargets = false,
                showClearBoost = false,
                enforceNonZeroWhenClearBoost = false,
                songLabels = songLabels,
                songLabelToQuery = songLabelToQuery,
            )

            AndroidUiStateStore.TASK_AP_S -> buildApsView(context, inflater, bridge)
            AndroidUiStateStore.TASK_START_GAME,
            AndroidUiStateStore.TASK_HIGH_LOW,
            AndroidUiStateStore.TASK_FISHING,
            AndroidUiStateStore.TASK_PUKA_FIGHT,
            AndroidUiStateStore.TASK_COOKING,
            -> buildMinigameOrStartView(context, inflater, bridge, taskKey)

            else -> return
        }

        val pad = (14 * context.resources.displayMetrics.density).toInt()
        val scroll = ScrollView(context).apply {
            setPadding(pad, pad / 2, pad, pad / 2)
            addView(bodyView)
        }

        AlertDialog.Builder(context)
            .setTitle(title)
            .setView(scroll)
            .setPositiveButton("完成", null)
            .show()
    }

    private fun makeAdapter(context: Context, items: List<String>): ArrayAdapter<String> =
        ArrayAdapter(context, android.R.layout.simple_spinner_item, items).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }

    private fun setSpinner(spinner: Spinner, pos: Int) {
        spinner.tag = pos
        spinner.setSelection(pos, false)
    }

    private fun watchSpinner(spinner: Spinner, isBinding: () -> Boolean, onChanged: (Int) -> Unit) {
        spinner.tag = spinner.selectedItemPosition
        spinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                val prev = spinner.tag as? Int
                spinner.tag = position
                if (!isBinding() && prev != position) {
                    onChanged(position)
                }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }
    }

    private fun watchText(edit: EditText, isBinding: () -> Boolean, onChanged: () -> Unit) {
        edit.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: Editable?) {
                if (!isBinding()) onChanged()
            }
        })
    }

    private fun applyHumanize(h: ViewHumanizeSectionBinding, cfg: AndroidUiStateStore.HumanizeConfig, isChart: Boolean) {
        h.root.visibility = if (isChart) View.VISIBLE else View.GONE
        h.switchHumanizeEnabled.isChecked = cfg.enabled
        h.layoutHumanizeFields.visibility = if (cfg.enabled) View.VISIBLE else View.GONE
        h.editHumanizeCount.setText(cfg.count.toString())
        h.editHumanizeMinMs.setText(String.format(Locale.US, "%.0f", cfg.minMs))
        h.editHumanizeMaxMs.setText(String.format(Locale.US, "%.0f", cfg.maxMs))
    }

    private fun readHumanize(h: ViewHumanizeSectionBinding): AndroidUiStateStore.HumanizeConfig {
        val cnt = h.editHumanizeCount.text?.toString()?.trim()?.toIntOrNull()?.coerceIn(0, 500) ?: 8
        val lo = h.editHumanizeMinMs.text?.toString()?.trim()?.toDoubleOrNull()?.coerceIn(0.0, 120.0) ?: 28.0
        val hi = h.editHumanizeMaxMs.text?.toString()?.trim()?.toDoubleOrNull()?.coerceIn(0.0, 120.0) ?: 42.0
        return AndroidUiStateStore.HumanizeConfig(
            enabled = h.switchHumanizeEnabled.isChecked,
            count = cnt,
            minMs = minOf(lo, hi),
            maxMs = maxOf(lo, hi),
        )
    }

    private fun wireHumanize(h: ViewHumanizeSectionBinding, isBinding: () -> Boolean, onSave: () -> Unit) {
        h.switchHumanizeEnabled.setOnCheckedChangeListener { _, checked ->
            h.layoutHumanizeFields.visibility = if (checked) View.VISIBLE else View.GONE
            if (!isBinding()) onSave()
        }
        watchText(h.editHumanizeCount, isBinding, onSave)
        watchText(h.editHumanizeMinMs, isBinding, onSave)
        watchText(h.editHumanizeMaxMs, isBinding, onSave)
    }

    private fun buildDailyView(inflater: LayoutInflater, bridge: AndroidHostBridge): View {
        val b = DialogConfigDailyBinding.inflate(inflater)
        var bindingFlag = true
        val cur = AndroidUiStateStore.getCachedState().daily
        b.switchDailyPark.isChecked = cur.park
        b.switchDailyCapsule.isChecked = cur.capsule
        b.switchDailyMissions.isChecked = cur.missions
        b.switchDailyPass.isChecked = cur.pass
        b.switchDailyEvent.isChecked = cur.event
        b.switchDailyShop.isChecked = cur.shop
        b.switchDailyGifts.isChecked = cur.gifts
        bindingFlag = false

        fun save() {
            if (bindingFlag) return
            val nextDaily = AndroidUiStateStore.DailyConfig(
                park = b.switchDailyPark.isChecked,
                capsule = b.switchDailyCapsule.isChecked,
                missions = b.switchDailyMissions.isChecked,
                pass = b.switchDailyPass.isChecked,
                event = b.switchDailyEvent.isChecked,
                shop = b.switchDailyShop.isChecked,
                gifts = b.switchDailyGifts.isChecked,
            )
            AndroidUiStateStore.updateState(bridge, AndroidUiStateStore.getCachedState().copy(daily = nextDaily))
        }

        for (sw in listOf(
            b.switchDailyPark,
            b.switchDailyCapsule,
            b.switchDailyMissions,
            b.switchDailyPass,
            b.switchDailyEvent,
            b.switchDailyShop,
            b.switchDailyGifts,
        )) {
            sw.setOnCheckedChangeListener { _, _ -> save() }
        }
        return b.root
    }

    private fun buildLiveTaskView(
        context: Context,
        inflater: LayoutInflater,
        bridge: AndroidHostBridge,
        taskKey: String,
        hint: String,
        showTargetScore: Boolean,
        showMultiOptions: Boolean,
        showEventTargets: Boolean,
        showClearBoost: Boolean,
        enforceNonZeroWhenClearBoost: Boolean,
        songLabels: List<String>,
        songLabelToQuery: Map<String, String>,
    ): View {
        val s = ViewLiveTaskSectionBinding.inflate(inflater)
        s.txtLiveModeHint.text = hint
        s.layoutTargetScoreRow.visibility = if (showTargetScore) View.VISIBLE else View.GONE
        s.layoutMultiOptions.visibility = if (showMultiOptions) View.VISIBLE else View.GONE
        s.layoutEventTargets.visibility = if (showEventTargets) View.VISIBLE else View.GONE
        s.switchLiveClearBoost.visibility = if (showClearBoost) View.VISIBLE else View.GONE

        s.spinnerLivePlayMethod.adapter = makeAdapter(context, AndroidUiStateStore.PLAY_METHOD_LABELS)
        s.spinnerLiveDifficulty.adapter = makeAdapter(context, AndroidUiStateStore.DIFFICULTY_VALUES)
        s.spinnerLiveSongMode.adapter = makeAdapter(context, AndroidUiStateStore.SONG_MODE_LABELS)
        s.spinnerLiveLbCost.adapter = makeAdapter(context, AndroidUiStateStore.LB_COST_OPTIONS)
        if (songLabels.isNotEmpty()) {
            s.inputLiveSong.setAdapter(
                ArrayAdapter(context, android.R.layout.simple_dropdown_item_1line, songLabels),
            )
        }

        val state0 = AndroidUiStateStore.getCachedState()
        val cfg0 = when (taskKey) {
            AndroidUiStateStore.TASK_MULTI_GRADE -> state0.multiGrade
            AndroidUiStateStore.TASK_MULTI_PARTY -> state0.multiParty
            AndroidUiStateStore.TASK_TARGET_SCORE -> state0.targetScore
            else -> state0.clearSolo
        }

        var bindingFlag = true
        setSpinner(s.spinnerLivePlayMethod, AndroidUiStateStore.PLAY_METHOD_VALUES.indexOf(cfg0.playMethod).coerceAtLeast(0))
        setSpinner(s.spinnerLiveDifficulty, AndroidUiStateStore.DIFFICULTY_VALUES.indexOf(cfg0.difficulty).coerceAtLeast(0))
        setSpinner(s.spinnerLiveSongMode, AndroidUiStateStore.SONG_MODE_VALUES.indexOf(cfg0.songMode).coerceAtLeast(0))
        setSpinner(s.spinnerLiveLbCost, AndroidUiStateStore.LB_COST_OPTIONS.indexOf(cfg0.lbCost).coerceAtLeast(0))
        s.inputLiveSong.setText(cfg0.song)
        s.editLiveSongList.setText(cfg0.songList)
        s.inputLiveSong.visibility = if (cfg0.songMode == "random") View.GONE else View.VISIBLE
        s.editLiveSongList.visibility = if (cfg0.songMode == "list") View.VISIBLE else View.GONE
        s.editLiveRuns.setText(cfg0.runs.toString())
        s.switchLiveClearBoost.isChecked = cfg0.clearBoost
        s.switchMultiPickup.isChecked = cfg0.multiPickup
        s.switchMultiReselectLeader.isChecked = cfg0.multiReselectLeader
        s.editTargetEventPt.setText(cfg0.targetEventPt.toString())
        s.editTargetEventBadges.setText(cfg0.targetEventBadges.toString())
        s.editLiveTargetScore.setText(if (cfg0.targetScore > 0L) cfg0.targetScore.toString() else "")
        s.switchLiveLbRefill.isChecked = cfg0.lbRefill
        s.layoutLiveLbRefillLimit.visibility = if (cfg0.lbRefill) View.VISIBLE else View.GONE
        s.editLiveLbRefillLimit.setText(cfg0.lbRefillLimit.toString())
        applyHumanize(s.humanize, cfg0.humanize, isChart = cfg0.playMethod == "chart")

        fun save() {
            if (bindingFlag) return
            val pm = AndroidUiStateStore.PLAY_METHOD_VALUES.getOrElse(s.spinnerLivePlayMethod.selectedItemPosition) { "chart" }
            val diff = AndroidUiStateStore.DIFFICULTY_VALUES.getOrElse(s.spinnerLiveDifficulty.selectedItemPosition) { "expert" }
            val sm = AndroidUiStateStore.SONG_MODE_VALUES.getOrElse(s.spinnerLiveSongMode.selectedItemPosition) { "current" }
            val rawSong = s.inputLiveSong.text?.toString()?.trim().orEmpty()
            val resolvedSong = songLabelToQuery[rawSong] ?: rawSong
            val lb = AndroidUiStateStore.LB_COST_OPTIONS.getOrElse(s.spinnerLiveLbCost.selectedItemPosition) { "自动" }
            val updated = AndroidUiStateStore.LiveTaskConfig(
                playMethod = pm,
                difficulty = diff,
                songMode = sm,
                song = resolvedSong,
                songList = s.editLiveSongList.text?.toString()?.trim().orEmpty(),
                lbCost = lb,
                runs = s.editLiveRuns.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                clearBoost = if (showTargetScore) false else s.switchLiveClearBoost.isChecked,
                lbRefill = s.switchLiveLbRefill.isChecked,
                lbRefillLimit = s.editLiveLbRefillLimit.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                targetEventPt = if (showEventTargets) {
                    s.editTargetEventPt.text?.toString()?.replace(",", "")?.trim()?.toLongOrNull()?.coerceAtLeast(0L) ?: 0L
                } else {
                    0L
                },
                targetEventBadges = if (showEventTargets) {
                    s.editTargetEventBadges.text?.toString()?.replace(",", "")?.trim()?.toLongOrNull()?.coerceAtLeast(0L) ?: 0L
                } else {
                    0L
                },
                targetScore = if (showTargetScore) {
                    s.editLiveTargetScore.text?.toString()?.replace(",", "")?.trim()?.toLongOrNull()?.coerceAtLeast(0L) ?: 0L
                } else {
                    0L
                },
                multiPickup = if (showMultiOptions) s.switchMultiPickup.isChecked else false,
                multiReselectLeader = if (showMultiOptions) s.switchMultiReselectLeader.isChecked else false,
                humanize = readHumanize(s.humanize),
            )
            val curState = AndroidUiStateStore.getCachedState()
            val nextState = when (taskKey) {
                AndroidUiStateStore.TASK_MULTI_GRADE -> curState.copy(multiGrade = updated)
                AndroidUiStateStore.TASK_MULTI_PARTY -> curState.copy(multiParty = updated)
                AndroidUiStateStore.TASK_TARGET_SCORE -> curState.copy(targetScore = updated)
                else -> curState.copy(clearSolo = updated)
            }
            AndroidUiStateStore.updateState(bridge, nextState)
        }

        val isB = { bindingFlag }
        watchSpinner(s.spinnerLivePlayMethod, isB) { pos ->
            val isChart = AndroidUiStateStore.PLAY_METHOD_VALUES.getOrNull(pos) == "chart"
            s.humanize.root.visibility = if (isChart) View.VISIBLE else View.GONE
            save()
        }
        watchSpinner(s.spinnerLiveDifficulty, isB) { save() }
        watchSpinner(s.spinnerLiveSongMode, isB) { pos ->
            val sm = AndroidUiStateStore.SONG_MODE_VALUES.getOrNull(pos) ?: "current"
            s.inputLiveSong.visibility = if (sm == "random") View.GONE else View.VISIBLE
            s.editLiveSongList.visibility = if (sm == "list") View.VISIBLE else View.GONE
            save()
        }
        watchSpinner(s.spinnerLiveLbCost, isB) { pos ->
            if (enforceNonZeroWhenClearBoost && s.switchLiveClearBoost.isChecked &&
                AndroidUiStateStore.LB_COST_OPTIONS.getOrNull(pos) == "0"
            ) {
                val autoIdx = AndroidUiStateStore.LB_COST_OPTIONS.indexOf("自动").coerceAtLeast(0)
                setSpinner(s.spinnerLiveLbCost, autoIdx)
                Toast.makeText(context, "清体力模式不能使用 0 能耗，已自动切换为「自动」", Toast.LENGTH_LONG).show()
                bridge.recordLog("WARNING", "清体力模式检测到能耗为 0，已自动切换为「自动」")
            }
            save()
        }
        s.switchLiveClearBoost.setOnCheckedChangeListener { _, checked ->
            if (!bindingFlag && enforceNonZeroWhenClearBoost && checked &&
                AndroidUiStateStore.LB_COST_OPTIONS.getOrNull(s.spinnerLiveLbCost.selectedItemPosition) == "0"
            ) {
                val autoIdx = AndroidUiStateStore.LB_COST_OPTIONS.indexOf("自动").coerceAtLeast(0)
                setSpinner(s.spinnerLiveLbCost, autoIdx)
                Toast.makeText(context, "清体力模式不能使用 0 能耗，已自动切换为「自动」", Toast.LENGTH_LONG).show()
            }
            save()
        }
        s.switchMultiPickup.setOnCheckedChangeListener { _, _ -> save() }
        s.switchMultiReselectLeader.setOnCheckedChangeListener { _, _ -> save() }
        s.switchLiveLbRefill.setOnCheckedChangeListener { _, checked ->
            s.layoutLiveLbRefillLimit.visibility = if (checked) View.VISIBLE else View.GONE
            save()
        }
        watchText(s.editLiveTargetScore, isB, ::save)
        watchText(s.inputLiveSong, isB, ::save)
        watchText(s.editLiveSongList, isB, ::save)
        watchText(s.editLiveRuns, isB, ::save)
        watchText(s.editTargetEventPt, isB, ::save)
        watchText(s.editTargetEventBadges, isB, ::save)
        watchText(s.editLiveLbRefillLimit, isB, ::save)
        wireHumanize(s.humanize, isB, ::save)

        s.root.post { bindingFlag = false }
        return s.root
    }

    private fun buildApsView(context: Context, inflater: LayoutInflater, bridge: AndroidHostBridge): View {
        val b = DialogConfigApsBinding.inflate(inflater)
        b.spinnerApsTarget.adapter = makeAdapter(context, AndroidUiStateStore.APS_TARGET_LABELS)
        b.spinnerApsPlayMethod.adapter = makeAdapter(context, AndroidUiStateStore.PLAY_METHOD_LABELS)
        b.spinnerApsLbCost.adapter = makeAdapter(context, AndroidUiStateStore.LB_COST_OPTIONS)

        val cfg = AndroidUiStateStore.getCachedState().apS
        var bindingFlag = true
        setSpinner(b.spinnerApsTarget, AndroidUiStateStore.APS_TARGET_VALUES.indexOf(cfg.target).coerceAtLeast(0))
        setSpinner(b.spinnerApsPlayMethod, AndroidUiStateStore.PLAY_METHOD_VALUES.indexOf(cfg.playMethod).coerceAtLeast(0))
        setSpinner(b.spinnerApsLbCost, AndroidUiStateStore.LB_COST_OPTIONS.indexOf(cfg.lbCost).coerceAtLeast(0))
        b.chkApsEasy.isChecked = cfg.diffEasy
        b.chkApsNormal.isChecked = cfg.diffNormal
        b.chkApsHard.isChecked = cfg.diffHard
        b.chkApsExpert.isChecked = cfg.diffExpert
        b.editApsMaxRetries.setText(cfg.maxRetries.toString())
        b.editApsRuns.setText(cfg.runs.toString())
        b.switchApsUseFilter.isChecked = cfg.useFilter
        b.switchApsLbRefill.isChecked = cfg.lbRefill
        b.layoutApsLbRefillLimit.visibility = if (cfg.lbRefill) View.VISIBLE else View.GONE
        b.editApsLbRefillLimit.setText(cfg.lbRefillLimit.toString())
        applyHumanize(b.humanizeAps, cfg.humanize, isChart = cfg.playMethod == "chart")

        fun save() {
            if (bindingFlag) return
            val updated = AndroidUiStateStore.ApSConfig(
                target = AndroidUiStateStore.APS_TARGET_VALUES.getOrElse(b.spinnerApsTarget.selectedItemPosition) { "both" },
                playMethod = AndroidUiStateStore.PLAY_METHOD_VALUES.getOrElse(b.spinnerApsPlayMethod.selectedItemPosition) { "chart" },
                diffEasy = b.chkApsEasy.isChecked,
                diffNormal = b.chkApsNormal.isChecked,
                diffHard = b.chkApsHard.isChecked,
                diffExpert = b.chkApsExpert.isChecked,
                maxRetries = b.editApsMaxRetries.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(1) ?: 2,
                runs = b.editApsRuns.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                lbCost = AndroidUiStateStore.LB_COST_OPTIONS.getOrElse(b.spinnerApsLbCost.selectedItemPosition) { "0" },
                useFilter = b.switchApsUseFilter.isChecked,
                lbRefill = b.switchApsLbRefill.isChecked,
                lbRefillLimit = b.editApsLbRefillLimit.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                humanize = readHumanize(b.humanizeAps),
            )
            AndroidUiStateStore.updateState(bridge, AndroidUiStateStore.getCachedState().copy(apS = updated))
        }

        val isB = { bindingFlag }
        watchSpinner(b.spinnerApsTarget, isB) { save() }
        watchSpinner(b.spinnerApsPlayMethod, isB) { pos ->
            val isChart = AndroidUiStateStore.PLAY_METHOD_VALUES.getOrNull(pos) == "chart"
            b.humanizeAps.root.visibility = if (isChart) View.VISIBLE else View.GONE
            save()
        }
        watchSpinner(b.spinnerApsLbCost, isB) { save() }
        for (cb in listOf(b.chkApsEasy, b.chkApsNormal, b.chkApsHard, b.chkApsExpert)) {
            cb.setOnCheckedChangeListener { _, _ -> save() }
        }
        b.switchApsUseFilter.setOnCheckedChangeListener { _, _ -> save() }
        b.switchApsLbRefill.setOnCheckedChangeListener { _, checked ->
            b.layoutApsLbRefillLimit.visibility = if (checked) View.VISIBLE else View.GONE
            save()
        }
        watchText(b.editApsMaxRetries, isB, ::save)
        watchText(b.editApsRuns, isB, ::save)
        watchText(b.editApsLbRefillLimit, isB, ::save)
        wireHumanize(b.humanizeAps, isB, ::save)

        b.root.post { bindingFlag = false }
        return b.root
    }

    private fun buildMinigameOrStartView(
        context: Context,
        inflater: LayoutInflater,
        bridge: AndroidHostBridge,
        taskKey: String,
    ): View {
        val b = DialogConfigMinigameBinding.inflate(inflater)
        b.sectionStartGame.visibility = if (taskKey == AndroidUiStateStore.TASK_START_GAME) View.VISIBLE else View.GONE
        b.sectionHighLow.visibility = if (taskKey == AndroidUiStateStore.TASK_HIGH_LOW) View.VISIBLE else View.GONE
        b.sectionFishing.visibility = if (taskKey == AndroidUiStateStore.TASK_FISHING) View.VISIBLE else View.GONE
        b.sectionPukaFight.visibility = if (taskKey == AndroidUiStateStore.TASK_PUKA_FIGHT) View.VISIBLE else View.GONE
        b.sectionCooking.visibility = if (taskKey == AndroidUiStateStore.TASK_COOKING) View.VISIBLE else View.GONE

        b.spinnerHlStrategy.adapter = makeAdapter(context, AndroidUiStateStore.HIGH_LOW_STRATEGY_LABELS)
        b.spinnerPukaDifficulty.adapter = makeAdapter(context, AndroidUiStateStore.PUKA_DIFF_LABELS)
        b.spinnerPukaBoardSize.adapter = makeAdapter(context, AndroidUiStateStore.PUKA_BOARD_SIZE_LABELS)
        b.spinnerCookingMode.adapter = makeAdapter(context, AndroidUiStateStore.COOKING_MODE_LABELS)
        b.spinnerCookingPointModel.adapter = makeAdapter(context, AndroidUiStateStore.COOKING_POINT_MODEL_LABELS)

        val st0 = AndroidUiStateStore.getCachedState()
        var bindingFlag = true

        // 1. start_game
        b.editStartGamePkg.setText(st0.startGame.packageName)
        b.editStartGameTimeout.setText(st0.startGame.timeoutS.toString())

        // 2. high_low
        setSpinner(b.spinnerHlStrategy, AndroidUiStateStore.HIGH_LOW_STRATEGY_VALUES.indexOf(st0.highLow.strategy).coerceAtLeast(0))
        b.editHlMaxCoins.setText(st0.highLow.maxCoins.toString())
        b.editHlMaxGames.setText(st0.highLow.maxGames.toString())
        b.editHlMaxSeconds.setText(st0.highLow.maxSeconds.toString())
        b.switchHlAutoNav.isChecked = st0.highLow.autoNav

        // 3. fishing
        b.editFishTargetCatches.setText(st0.fishing.targetCatches.toString())
        b.editFishTargetStreak.setText(st0.fishing.targetStreak.toString())
        b.editFishLead.setText(String.format(Locale.US, "%.2f", st0.fishing.lead))
        b.editFishFps.setText(st0.fishing.fps.toString())
        b.editFishMaxSeconds.setText(st0.fishing.maxSeconds.toString())
        b.switchFishOnce.isChecked = st0.fishing.once
        b.switchFishAutoNav.isChecked = st0.fishing.autoNav

        // 4. puka_fight
        setSpinner(b.spinnerPukaDifficulty, AndroidUiStateStore.PUKA_DIFF_VALUES.indexOf(st0.pukaFight.difficulty).coerceAtLeast(0))
        setSpinner(b.spinnerPukaBoardSize, AndroidUiStateStore.PUKA_BOARD_SIZE_VALUES.indexOf(st0.pukaFight.boardSize).coerceAtLeast(0))
        b.editPukaTargetGames.setText(st0.pukaFight.targetGames.toString())
        b.editPukaTargetWins.setText(st0.pukaFight.targetWins.toString())
        b.editPukaMoveDelay.setText(String.format(Locale.US, "%.2f", st0.pukaFight.moveDelay))
        b.editPukaMaxSeconds.setText(st0.pukaFight.maxSeconds.toString())
        b.switchPukaOnce.isChecked = st0.pukaFight.once
        b.switchPukaAutoNav.isChecked = st0.pukaFight.autoNav

        // 5. cooking
        setSpinner(b.spinnerCookingMode, if (st0.cooking.burstAfterDish) 0 else 1)
        setSpinner(
            b.spinnerCookingPointModel,
            AndroidUiStateStore.COOKING_POINT_MODEL_VALUES.indexOf(st0.cooking.pointModel).coerceAtLeast(0),
        )
        b.editCookingTargetGames.setText(st0.cooking.targetGames.toString())
        b.editCookingTargetTickets.setText(st0.cooking.targetTickets.toString())
        b.editCookingMaxSeconds.setText(st0.cooking.maxSeconds.toString())
        b.switchCookingZeroStamina.isChecked = st0.cooking.zeroStamina
        b.switchCookingAutoNav.isChecked = st0.cooking.autoNav

        fun refreshCookingModelStatus(pointModel: String) {
            if (taskKey != AndroidUiStateStore.TASK_COOKING) return
            b.txtCookingModelStatus.text = "模型状态（$pointModel）：正在检测…"
            bgExecutor.execute {
                val resStr = bridge.checkCookingModels(pointModel, verifyHash = false)
                val summary = try {
                    val obj = JSONObject(resStr)
                    val sumText = obj.optString("summary", "")
                    if (sumText.isNotBlank()) sumText else obj.optString("error", "未知状态")
                } catch (_: Throwable) {
                    "检测失败"
                }
                mainHandler.post {
                    b.txtCookingModelStatus.text = "模型状态（$pointModel）：$summary"
                }
            }
        }

        if (taskKey == AndroidUiStateStore.TASK_COOKING) {
            refreshCookingModelStatus(st0.cooking.pointModel)
            b.btnCookingDownloadModels.setOnClickListener {
                val pm = AndroidUiStateStore.COOKING_POINT_MODEL_VALUES
                    .getOrElse(b.spinnerCookingPointModel.selectedItemPosition) { "resnet18" }
                b.btnCookingDownloadModels.isEnabled = false
                b.txtCookingModelStatus.text = "正在后台下载并校验 ONNX 模型（$pm，约 237 MB），可在「记录/日志」查看进度…"
                bgExecutor.execute {
                    val resStr = bridge.downloadCookingModels(pm, forceRedownload = false)
                    val (ok, summary) = try {
                        val obj = JSONObject(resStr)
                        obj.optBoolean("ok", false) to obj.optString("summary", obj.optString("error", "完成"))
                    } catch (t: Throwable) {
                        false to "解析结果失败：${t.message}"
                    }
                    mainHandler.post {
                        b.btnCookingDownloadModels.isEnabled = true
                        b.txtCookingModelStatus.text = "模型状态（$pm）：$summary"
                        Toast.makeText(
                            context,
                            if (ok) "拼配厨房模型已就绪：$summary" else "拼配厨房模型下载失败：$summary",
                            Toast.LENGTH_LONG,
                        ).show()
                    }
                }
            }
        }

        fun save() {
            if (bindingFlag) return
            val cur = AndroidUiStateStore.getCachedState()
            val next = when (taskKey) {
                AndroidUiStateStore.TASK_START_GAME -> cur.copy(
                    startGame = AndroidUiStateStore.StartGameConfig(
                        packageName = b.editStartGamePkg.text?.toString()?.trim().orEmpty(),
                        timeoutS = b.editStartGameTimeout.text?.toString()?.trim()?.toIntOrNull()?.coerceIn(10, 300) ?: 90,
                    ),
                )

                AndroidUiStateStore.TASK_HIGH_LOW -> cur.copy(
                    highLow = AndroidUiStateStore.HighLowConfig(
                        strategy = AndroidUiStateStore.HIGH_LOW_STRATEGY_VALUES
                            .getOrElse(b.spinnerHlStrategy.selectedItemPosition) { "phased" },
                        maxCoins = b.editHlMaxCoins.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 20000,
                        maxGames = b.editHlMaxGames.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                        maxSeconds = b.editHlMaxSeconds.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                        autoNav = b.switchHlAutoNav.isChecked,
                    ),
                )

                AndroidUiStateStore.TASK_FISHING -> cur.copy(
                    fishing = AndroidUiStateStore.FishingConfig(
                        targetCatches = b.editFishTargetCatches.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                        targetStreak = b.editFishTargetStreak.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                        maxSeconds = b.editFishMaxSeconds.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                        once = b.switchFishOnce.isChecked,
                        autoNav = b.switchFishAutoNav.isChecked,
                        lead = b.editFishLead.text?.toString()?.trim()?.toDoubleOrNull()?.coerceIn(0.0, 0.8) ?: 0.20,
                        fps = b.editFishFps.text?.toString()?.trim()?.toIntOrNull()?.coerceIn(10, 60) ?: 30,
                    ),
                )

                AndroidUiStateStore.TASK_PUKA_FIGHT -> cur.copy(
                    pukaFight = AndroidUiStateStore.PukaFightConfig(
                        difficulty = AndroidUiStateStore.PUKA_DIFF_VALUES
                            .getOrElse(b.spinnerPukaDifficulty.selectedItemPosition) { "auto" },
                        boardSize = AndroidUiStateStore.PUKA_BOARD_SIZE_VALUES
                            .getOrElse(b.spinnerPukaBoardSize.selectedItemPosition) { "auto" },
                        targetGames = b.editPukaTargetGames.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                        targetWins = b.editPukaTargetWins.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                        maxSeconds = b.editPukaMaxSeconds.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                        moveDelay = b.editPukaMoveDelay.text?.toString()?.trim()?.toDoubleOrNull()?.coerceIn(0.05, 3.0) ?: 0.35,
                        once = b.switchPukaOnce.isChecked,
                        autoNav = b.switchPukaAutoNav.isChecked,
                    ),
                )

                AndroidUiStateStore.TASK_COOKING -> cur.copy(
                    cooking = AndroidUiStateStore.CookingConfig(
                        burstAfterDish = AndroidUiStateStore.COOKING_MODE_VALUES
                            .getOrElse(b.spinnerCookingMode.selectedItemPosition) { "burst" } == "burst",
                        zeroStamina = b.switchCookingZeroStamina.isChecked,
                        pointModel = AndroidUiStateStore.COOKING_POINT_MODEL_VALUES
                            .getOrElse(b.spinnerCookingPointModel.selectedItemPosition) { "resnet18" },
                        targetGames = b.editCookingTargetGames.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                        targetTickets = b.editCookingTargetTickets.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                        maxSeconds = b.editCookingMaxSeconds.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
                        autoNav = b.switchCookingAutoNav.isChecked,
                    ),
                )

                else -> cur
            }
            AndroidUiStateStore.updateState(bridge, next)
        }

        val isB = { bindingFlag }
        watchText(b.editStartGamePkg, isB, ::save)
        watchText(b.editStartGameTimeout, isB, ::save)
        watchSpinner(b.spinnerHlStrategy, isB) { save() }
        watchText(b.editHlMaxCoins, isB, ::save)
        watchText(b.editHlMaxGames, isB, ::save)
        watchText(b.editHlMaxSeconds, isB, ::save)
        b.switchHlAutoNav.setOnCheckedChangeListener { _, _ -> save() }
        watchText(b.editFishTargetCatches, isB, ::save)
        watchText(b.editFishTargetStreak, isB, ::save)
        watchText(b.editFishLead, isB, ::save)
        watchText(b.editFishFps, isB, ::save)
        watchText(b.editFishMaxSeconds, isB, ::save)
        b.switchFishOnce.setOnCheckedChangeListener { _, _ -> save() }
        b.switchFishAutoNav.setOnCheckedChangeListener { _, _ -> save() }
        watchSpinner(b.spinnerPukaDifficulty, isB) { save() }
        watchSpinner(b.spinnerPukaBoardSize, isB) { save() }
        watchText(b.editPukaTargetGames, isB, ::save)
        watchText(b.editPukaTargetWins, isB, ::save)
        watchText(b.editPukaMoveDelay, isB, ::save)
        watchText(b.editPukaMaxSeconds, isB, ::save)
        b.switchPukaOnce.setOnCheckedChangeListener { _, _ -> save() }
        b.switchPukaAutoNav.setOnCheckedChangeListener { _, _ -> save() }
        watchSpinner(b.spinnerCookingMode, isB) { save() }
        watchSpinner(b.spinnerCookingPointModel, isB) { pos ->
            save()
            val pm = AndroidUiStateStore.COOKING_POINT_MODEL_VALUES.getOrElse(pos) { "resnet18" }
            refreshCookingModelStatus(pm)
        }
        watchText(b.editCookingTargetGames, isB, ::save)
        watchText(b.editCookingTargetTickets, isB, ::save)
        watchText(b.editCookingMaxSeconds, isB, ::save)
        b.switchCookingZeroStamina.setOnCheckedChangeListener { _, _ -> save() }
        b.switchCookingAutoNav.setOnCheckedChangeListener { _, _ -> save() }

        b.root.post { bindingFlag = false }
        return b.root
    }
}
