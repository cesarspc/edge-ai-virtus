package co.virtus.poc

import android.graphics.Bitmap
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

internal object PhotoInput {
    private const val MAX_SIDE = 2048

    fun decode(file: File): Bitmap = ImageDecoder.decodeBitmap(ImageDecoder.createSource(file)) { decoder, info, _ ->
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
        val width = info.size.width
        val height = info.size.height
        val scale = min(1.0, MAX_SIDE.toDouble() / max(width, height))
        if (scale < 1.0) {
            decoder.setTargetSize(max(1, (width * scale).toInt()), max(1, (height * scale).toInt()))
        }
    }

    fun tensor(source: Bitmap, shorter: Int, crop: Int, mean: FloatArray, std: FloatArray): FloatBuffer {
        val short = min(source.width, source.height)
        val resizedWidth = (source.width.toLong() * shorter / short).toInt()
        val resizedHeight = (source.height.toLong() * shorter / short).toInt()
        require(resizedWidth <= 8192 && resizedHeight <= 8192) { "Relación de aspecto extrema" }
        val resized = Bitmap.createScaledBitmap(source, resizedWidth, resizedHeight, true)
        val left = Math.rint((resizedWidth - crop) / 2.0).toInt()
        val top = Math.rint((resizedHeight - crop) / 2.0).toInt()
        val pixels = IntArray(crop * crop)
        try {
            resized.getPixels(pixels, 0, crop, left, top, crop, crop)
        } finally {
            if (resized !== source) resized.recycle()
        }
        val buffer = ByteBuffer.allocateDirect(pixels.size * 3 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        for (channel in 0..2) {
            val shift = 16 - 8 * channel
            for (pixel in pixels) {
                val value = ((pixel ushr shift) and 0xff) / 255f
                buffer.put((value - mean[channel]) / std[channel])
            }
        }
        buffer.rewind()
        return buffer
    }
}
