package co.virtus.poc

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.res.AssetManager
import android.graphics.Bitmap
import android.os.SystemClock
import org.json.JSONObject
import java.io.Closeable
import java.security.MessageDigest
import kotlin.math.exp

data class Classification(val classes: List<String>, val scores: FloatArray, val elapsedMs: Long)

/** Owns one CPU inference session. Calls and close run on the same worker. */
class VirtusClassifier(assets: AssetManager) : Closeable {
    private val metadata = assets.open("model_metadata.json").bufferedReader().use { JSONObject(it.readText()) }
    val classes = metadata.getJSONArray("classes").let { names ->
        List(names.length()) { names.getString(it) }
    }
    private val inputName = metadata.getString("input_name")
    private val outputName = metadata.getString("output_name")
    private val resizeShorter = metadata.getInt("resize_shorter")
    private val cropSize = metadata.getInt("crop_size")
    private val mean = readChannels("mean")
    private val std = readChannels("std")
    private val shape = longArrayOf(1, 3, cropSize.toLong(), cropSize.toLong())
    private val environment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        require(classes.size == 10 && classes.distinct().size == classes.size)
        require(cropSize in 1..512 && resizeShorter in cropSize..512)
        require(mean.all(Float::isFinite) && std.all { it.isFinite() && it > 0 })
        val model = assets.open("virtus_classifier.onnx").use { it.readBytes() }
        val hash = MessageDigest.getInstance("SHA-256").digest(model)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
        check(hash.equals(metadata.getString("sha256"), ignoreCase = true)) {
            "SHA-256 del modelo no coincide"
        }
        session = OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(2)
            environment.createSession(model, options)
        }
        try {
            check((session.inputInfo[inputName]?.info as? TensorInfo)?.shape?.contentEquals(shape) == true)
            check((session.outputInfo[outputName]?.info as? TensorInfo)?.shape
                ?.contentEquals(longArrayOf(1, classes.size.toLong())) == true)
        } catch (e: Exception) {
            session.close()
            throw e
        }
    }

    private fun readChannels(key: String): FloatArray {
        val array = metadata.getJSONArray(key)
        require(array.length() == 3)
        return FloatArray(3) { array.getDouble(it).toFloat() }
    }

    fun classify(bitmap: Bitmap): Classification {
        val start = SystemClock.elapsedRealtime()
        val buffer = PhotoInput.tensor(bitmap, resizeShorter, cropSize, mean, std)
        val logits = OnnxTensor.createTensor(environment, buffer, shape).use { input ->
            session.run(mapOf(inputName to input), setOf(outputName)).use { output ->
                val rows = output[outputName].orElseThrow { IllegalStateException("Salida ausente") }.value as Array<*>
                (rows.single() as FloatArray).copyOf()
            }
        }
        check(logits.size == classes.size && logits.all(Float::isFinite))
        val maximum = logits.max()
        val exponents = logits.map { exp((it - maximum).toDouble()) }
        val denominator = exponents.sum()
        val scores = FloatArray(logits.size) { (exponents[it] / denominator).toFloat() }
        return Classification(classes, scores, SystemClock.elapsedRealtime() - start)
    }

    override fun close() = session.close()
}
