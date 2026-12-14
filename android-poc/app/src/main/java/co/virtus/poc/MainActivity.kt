package co.virtus.poc

import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import java.io.File
import java.io.IOException
import java.text.NumberFormat
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private val worker = Executors.newSingleThreadExecutor()
    private var classifier: VirtusClassifier? = null // Accessed on the worker.
    private var pendingCamera: File? = null
    private var selectedFile: File? = null
    private var selectedBitmap: Bitmap? = null
    private var result: Classification? = null
    private lateinit var photoDirectory: File
    private lateinit var preview: ImageView
    private lateinit var capture: Button
    private lateinit var pick: Button
    private lateinit var analyze: Button
    private lateinit var status: TextView

    private val camera = registerForActivityResult(object : ActivityResultContracts.TakePicture() {
        override fun createIntent(context: Context, input: Uri): Intent =
            super.createIntent(context, input).apply {
                clipData = ClipData.newRawUri("photo", input)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
            }
    }) { accepted ->
        val file = pendingCamera
        pendingCamera = null
        if (accepted && file != null) {
            loadPhoto(file, keepOnFailure = false)
        } else {
            file?.delete()
        }
    }

    private val picker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) importPhoto(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        val root = findViewById<View>(R.id.root_scroll)
        val padding = intArrayOf(root.paddingLeft, root.paddingTop, root.paddingRight, root.paddingBottom)
        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            view.setPadding(padding[0] + bars.left, padding[1] + bars.top,
                padding[2] + bars.right, padding[3] + bars.bottom)
            insets
        }
        ViewCompat.requestApplyInsets(root)
        photoDirectory = File(cacheDir, "camera")
        preview = findViewById(R.id.preview)
        capture = findViewById(R.id.capture)
        pick = findViewById(R.id.pick)
        analyze = findViewById(R.id.analyze)
        status = findViewById(R.id.status)
        capture.setOnClickListener { capturePhoto() }
        pick.setOnClickListener {
            try {
                picker.launch("image/*")
            } catch (e: ActivityNotFoundException) {
                status.setText(R.string.error_picker)
            }
        }
        analyze.setOnClickListener { evaluatePhoto() }
        pendingCamera = savedInstanceState?.getString("pending")?.let { File(photoDirectory, it) }
        val prior = savedInstanceState?.getString("selected")?.let { File(photoDirectory, it) }
        if (prior?.isFile == true) {
            val names = savedInstanceState.getStringArrayList("classes")
            val scores = savedInstanceState.getFloatArray("scores")
            val restored = if (names != null && scores != null && names.size == scores.size) {
                Classification(names, scores, savedInstanceState.getLong("elapsed"))
            } else null
            loadPhoto(prior, keepOnFailure = true, restored = restored)
        }
        val inFlight = pendingCamera
        worker.execute {
            val cutoff = System.currentTimeMillis() - 86_400_000
            photoDirectory.listFiles()?.filter { it.lastModified() < cutoff && it != prior && it != inFlight }
                ?.forEach { it.delete() }
        }
    }

    override fun onSaveInstanceState(state: Bundle) {
        state.putString("pending", pendingCamera?.name)
        state.putString("selected", selectedFile?.name)
        result?.let {
            state.putStringArrayList("classes", ArrayList(it.classes))
            state.putFloatArray("scores", it.scores)
            state.putLong("elapsed", it.elapsedMs)
        }
        super.onSaveInstanceState(state)
    }

    private fun newPhoto(): File {
        photoDirectory.mkdirs()
        return File.createTempFile("photo_", ".jpg", photoDirectory)
    }

    private fun capturePhoto() {
        try {
            val file = newPhoto()
            pendingCamera = file
            camera.launch(FileProvider.getUriForFile(this, "$packageName.photos", file))
        } catch (e: Exception) {
            pendingCamera?.delete()
            pendingCamera = null
            showError(R.string.error_camera, e)
        }
    }

    private fun importPhoto(uri: Uri) {
        setBusy(true, R.string.loading_photo)
        worker.execute {
            var file: File? = null
            try {
                val target = newPhoto()
                file = target
                val input = contentResolver.openInputStream(uri) ?: throw IOException("Sin datos")
                input.use { source ->
                    target.outputStream().use { output ->
                        val buffer = ByteArray(32_768)
                        var total = 0L
                        while (true) {
                            val read = source.read(buffer)
                            if (read < 0) break
                            total += read
                            if (total > 30L * 1024 * 1024) throw IOException("Foto superior a 30 MiB")
                            output.write(buffer, 0, read)
                        }
                    }
                }
                finishPhoto(target, PhotoInput.decode(target), restored = null, keepOnDestroy = false)
            } catch (e: Exception) {
                file?.delete()
                runOnUiThread { showError(R.string.error_photo, e) }
            }
        }
    }

    private fun loadPhoto(file: File, keepOnFailure: Boolean, restored: Classification? = null) {
        setBusy(true, R.string.loading_photo)
        worker.execute {
            try {
                finishPhoto(file, PhotoInput.decode(file), restored, keepOnDestroy = keepOnFailure)
            } catch (e: Exception) {
                if (!keepOnFailure) file.delete()
                runOnUiThread { showError(R.string.error_photo, e) }
            }
        }
    }

    private fun finishPhoto(file: File, bitmap: Bitmap, restored: Classification?, keepOnDestroy: Boolean) {
        runOnUiThread {
            if (isDestroyed || isFinishing) {
                bitmap.recycle()
                if (!keepOnDestroy) file.delete()
                return@runOnUiThread
            }
            selectedFile?.takeIf { it != file }?.delete()
            selectedFile = file
            selectedBitmap = bitmap
            result = null
            findViewById<View>(R.id.result).visibility = View.GONE
            findViewById<View>(R.id.photo_empty).visibility = View.GONE
            preview.setImageBitmap(bitmap)
            preview.visibility = View.VISIBLE
            setBusy(false, R.string.photo_ready)
            restored?.let { showResult(it) }
        }
    }

    private fun evaluatePhoto() {
        val bitmap = selectedBitmap ?: return
        setBusy(true, R.string.analyzing_photo)
        worker.execute {
            try {
                val model = classifier ?: VirtusClassifier(assets).also { classifier = it }
                val prediction = model.classify(bitmap)
                runOnUiThread {
                    if (!isDestroyed && !isFinishing) showResult(prediction)
                }
            } catch (e: Exception) {
                runOnUiThread { showError(R.string.error_analysis, e) }
            } catch (e: LinkageError) {
                runOnUiThread { showError(R.string.error_analysis, e) }
            }
        }
    }

    private fun showResult(prediction: Classification) {
        result = prediction
        val top = prediction.scores.indices.sortedByDescending { prediction.scores[it] }.take(3)
        val percent = NumberFormat.getPercentInstance().apply { maximumFractionDigits = 1 }
        val best = top.first()
        findViewById<TextView>(R.id.genus).text = prediction.classes[best]
        findViewById<TextView>(R.id.score).text =
            getString(R.string.model_score, percent.format(prediction.scores[best].toDouble()))
        findViewById<TextView>(R.id.alternatives).text = top.drop(1).joinToString("\n") { index ->
            getString(R.string.alternative_score, prediction.classes[index],
                percent.format(prediction.scores[index].toDouble()))
        }
        findViewById<TextView>(R.id.timing).text = getString(R.string.analysis_time, prediction.elapsedMs)
        val panel = findViewById<View>(R.id.result)
        panel.visibility = View.VISIBLE
        setBusy(false, R.string.result_ready)
        val scroll = findViewById<ScrollView>(R.id.root_scroll)
        scroll.post { scroll.smoothScrollTo(0, panel.bottom) }
    }

    private fun setBusy(busy: Boolean, message: Int) {
        capture.isEnabled = !busy
        pick.isEnabled = !busy
        analyze.isEnabled = !busy
        analyze.visibility = if (selectedBitmap != null) View.VISIBLE else View.GONE
        findViewById<View>(R.id.progress).visibility = if (busy) View.VISIBLE else View.GONE
        status.setText(message)
    }

    private fun showError(message: Int, error: Throwable) {
        Log.w("VirtusPoC", getString(message), error)
        if (!isDestroyed && !isFinishing) setBusy(false, message)
    }

    override fun onDestroy() {
        worker.execute { classifier?.close() }
        worker.shutdown()
        super.onDestroy()
    }
}
