package co.virtus.poc

import android.graphics.Bitmap
import android.graphics.Color
import android.media.ExifInterface
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.IOException
import kotlin.math.exp

@RunWith(AndroidJUnit4::class)
class MobileInferenceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test
    fun androidInferenceMatchesExportedReference() {
        val side = 224
        val pixels = IntArray(side * side) { i ->
            val x = i % side
            val y = i / side
            Color.rgb((3 * x + 5 * y + 13) % 256, (7 * x + 2 * y + 29) % 256, (x + 11 * y + 41) % 256)
        }
        val bitmap = Bitmap.createBitmap(pixels, side, side, Bitmap.Config.ARGB_8888)
        val fixture = context.assets.open("model_metadata.json").bufferedReader().use { JSONObject(it.readText()) }
            .getJSONObject("desktop_parity").getJSONArray("cases").getJSONObject(0)
        assertEquals("synthetic_square", fixture.getString("case"))
        val logits = fixture.getJSONArray("reference_logits")
        val weights = List(logits.length()) { exp(logits.getDouble(it)) }
        val total = weights.sum()
        val expectedTop = fixture.getJSONArray("top3").let { top -> List(top.length()) { top.getInt(it) } }
        try {
            VirtusClassifier(context.assets).use { classifier ->
                val prediction = classifier.classify(bitmap)
                assertEquals(10, prediction.classes.size)
                val top = prediction.scores.indices.sortedByDescending { prediction.scores[it] }.take(3)
                assertEquals(expectedTop, top)
                weights.forEachIndexed { i, weight ->
                    assertEquals("score[$i]", weight / total, prediction.scores[i].toDouble(), 1e-4)
                }
            }
        } finally {
            bitmap.recycle()
        }
    }

    @Test
    fun decodeHonorsExifAndRejectsAnInvalidPhoto() {
        val jpeg = File.createTempFile("orientation", ".jpg", context.cacheDir)
        val bitmap = Bitmap.createBitmap(80, 120, Bitmap.Config.ARGB_8888)
        try {
            jpeg.outputStream().use { bitmap.compress(Bitmap.CompressFormat.JPEG, 90, it) }
            ExifInterface(jpeg.path).apply {
                setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_ROTATE_90.toString())
                saveAttributes()
            }
            val oriented = PhotoInput.decode(jpeg)
            try {
                assertEquals(120, oriented.width)
                assertEquals(80, oriented.height)
            } finally {
                oriented.recycle()
            }
            jpeg.writeText("not an image")
            assertThrows(IOException::class.java) { PhotoInput.decode(jpeg) }
        } finally {
            bitmap.recycle()
            jpeg.delete()
        }
    }
}
