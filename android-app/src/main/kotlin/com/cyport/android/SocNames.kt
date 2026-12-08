package com.cyport.android

import android.os.Build

/**
 * The phone's SoC for people: the marketing name for ro.soc.model. The only table of these names: the launcher shows
 * it, and GameActivity passes [brand] to the runtime (CyPortJni.nativeSetSocName), which puts it in the log's device
 * line and in the CPU name the game reads (machdep.cpu.brand_string). A chip the table does not know shows as vendor +
 * model ("Qualcomm SM7325"), which is still exact. Entries only where the model number is known for certain.
 */
object SocNames {
    private val NAMES = listOf(
        "MT6991" to "Dimensity 9400+",
        "MT6989" to "Dimensity 9300",
        "MT6985" to "Dimensity 9200",
        "MT6983" to "Dimensity 9000",
        "MT6897" to "Dimensity 8300",
        "MT6895" to "Dimensity 8100",
    )

    private fun prop(v: String?): String = v?.trim()?.takeUnless { it.isEmpty() || it == Build.UNKNOWN } ?: ""

    /** ro.soc.model ("MT6991"), "" when the phone does not set it. */
    val model: String get() = prop(Build.SOC_MODEL)

    /** ro.soc.manufacturer in plain words. */
    val vendor: String
        get() = when (val v = prop(Build.SOC_MANUFACTURER)) {
            "Mediatek", "MTK" -> "MediaTek"
            else -> v
        }

    /** "Dimensity 9400+"; vendor + model when the table does not know the chip; the board name as a last resort. */
    fun brand(): String {
        val m = model
        NAMES.firstOrNull { m.startsWith(it.first) }?.let { return it.second }
        val v = vendor
        return when {
            m.isNotEmpty() && v.isNotEmpty() && !m.contains(v) -> "$v $m"
            m.isNotEmpty() -> m
            else -> prop(Build.BOARD).ifEmpty { prop(Build.HARDWARE) }.ifEmpty { "?" }
        }
    }

    /** "Snapdragon 8s Gen 4 (SM8735)" for the launcher's screens (the model only when the name is not just it). */
    fun display(): String {
        val b = brand()
        val m = model
        return if (m.isNotEmpty() && !b.contains(m)) "$b ($m)" else b
    }
}
