package com.k2fsa.sherpa.ncnn

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaRecorder
import android.net.Uri
import android.os.Bundle
import android.text.method.ScrollingMovementMethod
import android.util.Log
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import com.google.firebase.crashlytics.buildtools.reloc.com.google.common.io.ByteStreams.toByteArray
import com.google.firebase.crashlytics.buildtools.reloc.org.apache.commons.io.output.ByteArrayOutputStream
import com.rokid.demoapp.SherpaNcnnAsr
import com.k2fsa.sherpa.ncnn.OfflineRecognizer
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.ShortBuffer
import kotlin.concurrent.thread
import kotlin.math.min

private const val TAG = "sherpa-ncnn"
private const val REQUEST_RECORD_AUDIO_PERMISSION = 200

class MainActivity : AppCompatActivity() {
    private val permissions: Array<String> = arrayOf(Manifest.permission.RECORD_AUDIO)

    // If there is a GPU and useGPU is true, we will use GPU
    // If there is no GPU and useGPU is true, we won't use GPU
    private val useGPU: Boolean = true

    private lateinit var model: SherpaNcnn
    private var audioRecord: AudioRecord? = null
    private lateinit var recordButton: Button
    private lateinit var textView: TextView
    private var recordingThread: Thread? = null

    private val audioSource = MediaRecorder.AudioSource.MIC
    private val sampleRateInHz = 16000
    private val channelConfig = AudioFormat.CHANNEL_IN_MONO

    // Note: We don't use AudioFormat.ENCODING_PCM_FLOAT
    // since the AudioRecord.read(float[]) needs API level >= 23
    // but we are targeting API level >= 21
    private val audioFormat = AudioFormat.ENCODING_PCM_16BIT
    private var idx: Int = 0
    private var lastText: String = ""
    private var overallText = ""

    @Volatile
    private var isRecording: Boolean = false

    private val sampleRate = 16000

    private val bufferStream = ByteArrayOutputStream()
    private var lastVoiceTime = 0L
    private val silenceThreshold = 950     // amplitude threshold
    private val silenceDurationMs = 80    // endpointing time


    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        val permissionToRecordAccepted = if (requestCode == REQUEST_RECORD_AUDIO_PERMISSION) {
            grantResults[0] == PackageManager.PERMISSION_GRANTED
        } else {
            false
        }

        if (!permissionToRecordAccepted) {
            Log.e(TAG, "Audio record is disallowed")
            finish()
        }

        Log.i(TAG, "Audio record is permitted")
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        val files = assets.list("sherpa-ncnn-conv-emformer-transducer-2022-12-06")
        Log.w("ASSETS", "List of FILES = ${files?.joinToString()}")

        // 🔹 Request microphone permission here
        ActivityCompat.requestPermissions(
            this,
            arrayOf(Manifest.permission.RECORD_AUDIO),
            REQUEST_RECORD_AUDIO_PERMISSION
        )

        Log.i(TAG, "Start to initialize model")
        initModel(this)
        Log.i(TAG, "Finished initializing model")

        recordButton = findViewById(R.id.record_button)
        recordButton.setOnClickListener { onclick() }

        textView = findViewById(R.id.my_text)
        textView.movementMethod = ScrollingMovementMethod()
    }

    private fun onclick() {
        if (!isRecording) {
            val ret = initMicrophone()
            if (!ret) {
                Log.e(TAG, "Failed to initialize microphone")
                return
            }

            Log.i(TAG, "state: ${audioRecord?.state}")
            audioRecord!!.startRecording()
            recordButton.setText(R.string.stop)
            isRecording = true
            overallText = ""
            textView.text = ""
            lastText = ""
            idx = 0

//            recordingThread = thread(true) {
//                processSamples()
//            }
            Thread { processSamples() }.start()

            Log.i(TAG, "Started recording")
        } else {
//            onEndpointDetected()
            isRecording = false
            audioRecord?.stop()
            audioRecord?.release()
            audioRecord = null
            recordButton.setText(R.string.start)  // Reset button text on stop

            // Now it is safe:
            Log.i(TAG, "Stopped recording")
        }
    }

    // 1️⃣ Load MP4 from assets
    fun loadMp4FromAssets(context: Context, assetName: String): File {
        val tempFile = File(context.cacheDir, assetName)
        context.assets.open(assetName).use { input ->
            FileOutputStream(tempFile).use { output ->
                input.copyTo(output)
            }
        }
        return tempFile
    }

    // 2️⃣ Decode MP4 audio → PCM16 little-endian
    fun decodeMp4ToPCM16(mp4File: File): Triple<ByteArray, Int, Int> {
        val extractor = MediaExtractor().apply { setDataSource(mp4File.absolutePath) }
        var trackIndex = -1
        for (i in 0 until extractor.trackCount) {
            val mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME)
            if (mime?.startsWith("audio/") == true) { trackIndex = i; break }
        }
        require(trackIndex >= 0) { "No audio track found" }

        extractor.selectTrack(trackIndex)
        val format = extractor.getTrackFormat(trackIndex)
        val codec = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!).apply {
            configure(format, null, null, 0)
            start()
        }

        val bufferInfo = MediaCodec.BufferInfo()
        val outStream = java.io.ByteArrayOutputStream()
        val inputRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        val channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)

        var inputDone = false
        var outputDone = false
        while (!outputDone) {
            if (!inputDone) {
                val idx = codec.dequeueInputBuffer(10000)
                if (idx >= 0) {
                    val buffer = codec.getInputBuffer(idx)!!
                    val sampleSize = extractor.readSampleData(buffer, 0)
                    codec.queueInputBuffer(
                        idx, 0, if (sampleSize < 0) 0 else sampleSize,
                        if (sampleSize < 0) 0L else extractor.sampleTime,
                        if (sampleSize < 0) MediaCodec.BUFFER_FLAG_END_OF_STREAM else 0
                    )
                    if (sampleSize < 0) inputDone = true else extractor.advance()
                }
            }

            val outIdx = codec.dequeueOutputBuffer(bufferInfo, 10000)
            when {
                outIdx >= 0 -> {
                    val chunk = ByteArray(bufferInfo.size).apply {
                        codec.getOutputBuffer(outIdx)!!.get(this)
                    }
                    outStream.write(chunk)
                    codec.releaseOutputBuffer(outIdx, false)
                    if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
                }
                outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {}
            }
        }

        codec.stop(); codec.release(); extractor.release()
        return Triple(outStream.toByteArray(), inputRate, channels)
    }

    fun toShortArray(pcm: ByteArray): ShortArray {
        val buffer = ByteBuffer.wrap(pcm)
            .order(ByteOrder.LITTLE_ENDIAN)
            .asShortBuffer()

        val shorts = ShortArray(buffer.remaining())
        buffer.get(shorts)
        return shorts
    }

    private fun ShortArrayToByteArray(samples: ShortArray, count: Int): ByteArray {
        val output = ByteArray(count * 2)
        var i = 0
        for (s in samples.take(count)) {
            output[i++] = (s.toInt() and 0xFF).toByte()
            output[i++] = ((s.toInt() shr 8) and 0xFF).toByte()
        }
        return output
    }


    fun resampleTo16kHzHighQuality(inputPCM16: ShortArray, inputRate: Int): ShortArray {
        val inputBuffer = ShortBuffer.wrap(inputPCM16)

        val ratio = 16000f / inputRate
        val outputLength = (inputPCM16.size * ratio).toInt()
        val output = ShortArray(outputLength)

        for (i in 0 until outputLength) {
            val srcPos = i / ratio
            val i1 = srcPos.toInt()
            val i2 = min(i1 + 1, inputPCM16.size - 1)
            val fraction = srcPos - i1
            output[i] = ((inputPCM16[i1] * (1 - fraction) +
                    inputPCM16[i2] * (fraction)).toInt()).toShort()
        }

        return output
    }

    fun normalizePCM(shorts: ShortArray, targetRms: Int = 5000): ShortArray {
        val rms = kotlin.math.sqrt(shorts.map { it * it }.average())
        val gain = targetRms / rms

        return ShortArray(shorts.size) { i ->
            (shorts[i] * gain).toInt().coerceIn(-32768, 32767).toShort()
        }
    }

    fun noiseGate(data: ShortArray, threshold: Int = 500): ShortArray {
        return data.map { if (kotlin.math.abs(it.toInt()) < threshold) 0 else it }.toShortArray()
    }

    private fun onEndpointDetected() {
        val pcmData: ByteArray
        synchronized(bufferStream) {
            pcmData = bufferStream.toByteArray()
            bufferStream.reset()
        }

        if (pcmData.isNotEmpty()) {
            val text = sherpaAsr?.recognize(pcmData)
            if (text != null && text != "嗯") overallText += "$text "
            runOnUiThread {
                textView.text = "You said:\n$overallText"
            }
        }

        lastVoiceTime = System.currentTimeMillis()
    }

//    fun transcribeMp4() {
//        // 1. Copy to cache
//        val mp4File = loadMp4FromAssets(this, "sample_audio.mp4")
////
////        // 2. Decode MP4 → PCM
////        val (pcmData, sampleRate, channels) = decodeMp4ToPCM16(mp4File)
////
////        val sample = convertToSherpaPCM16(pcmData, sampleRate, channels)
////
//        val (pcm, rate, channels) = decodeMp4ToPCM16(mp4File)
//
//        // convert to mono
//        val mono = toMono(pcm, channels)
//
//        // convert to ShortArray
//        val shortPCM = toShortArray(mono)
//
//        // noise reduction
//        val reduced = noiseGate(shortPCM)
//
//        // resample with HQ method
//        val resampled = resampleTo16kHzHighQuality(reduced, rate)
//
//        // normalize
//        val normalized = normalizePCM(resampled)
//
//        // convert back to ByteArray
//        val bytes = toByteArray(normalized)
//
////        Log.d("PCM", "Voice present = ${hasVoice(pcmData)}")
//
//        Log.d("PCM", "Sherpa ASR = ${sherpaAsr}")
//
//        Log.d("PCM", "Recogniser Present = ${sherpaAsr?.isAvailable()}")
//
//        val text = sherpaAsr?.recognize(bytes)
//
//        // 4. Cleanup
//        sherpaAsr?.cleanup()
//
//        runOnUiThread {
//            textView.text = "Result:\n$text"
//        }
//    }


    private fun processSamples() {

        val interval = 0.1
        val bufferSize = (interval * sampleRateInHz).toInt()
        val buffer = ShortArray(bufferSize)

        while (isRecording) {
            val read = audioRecord?.read(buffer, 0, buffer.size) ?: 0
            if (read <= 0) continue

            val bytes = ShortArrayToByteArray(buffer, read)
            synchronized(bufferStream) {
                bufferStream.write(bytes)
            }


            Log.d("PCM", "Buffer = ${buffer.take(read)}")
            val hasVoice = buffer.take(read).any { kotlin.math.abs(it.toInt()) > silenceThreshold }
            Log.d("PCM", "Has Voice = $hasVoice")
            if (hasVoice) {
                lastVoiceTime = System.currentTimeMillis()
                Log.d("PCM", "Last Voice Time = ${System.currentTimeMillis()}")
            }

            val elapsed = System.currentTimeMillis() - lastVoiceTime

            Log.d("PCM", "Elapsed Time = $elapsed Silence Duration = $silenceDurationMs")

            if (elapsed > silenceDurationMs) {
                onEndpointDetected()
            }
//            onEndpointDetected()
        }

        // Remove cleanup here!

        // if (isRecording) transcribeMp4()
    }

    private fun initMicrophone(): Boolean {
        if (ActivityCompat.checkSelfPermission(
                this,
                Manifest.permission.RECORD_AUDIO
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, permissions, REQUEST_RECORD_AUDIO_PERMISSION)
            return false
        }

        val numBytes = AudioRecord.getMinBufferSize(sampleRateInHz, channelConfig, audioFormat)
        Log.i(
            TAG,
            "buffer size in milliseconds: ${numBytes * 1000.0f / sampleRateInHz}"
        )

        audioRecord = AudioRecord(
            audioSource,
            sampleRateInHz,
            channelConfig,
            audioFormat,
            numBytes * 2 // a sample has two bytes as we are using 16-bit PCM
        )
        return true
    }

    private var sherpaAsr: SherpaNcnnAsr? = null

    private fun initModel(context : Context) {

        initializeSherpaAsr(context.applicationContext)

    }


    /**
     * Initialize Sherpa NCNN ASR
     */
    private fun initializeSherpaAsr(context: Context?) {


        try {
            if (sherpaAsr == null) {
                sherpaAsr = SherpaNcnnAsr()
            }
           var isSuccess =  sherpaAsr?.initialize(
                context = context,
                modelPath = SHERPA_MODEL_DIR,
                language = "en",
            ) ?: false
            if (isSuccess) {
                Log.d(TAG, "✅ Sherpa NCNN ASR initialized successfully")
            } else {
                Log.w(TAG, "⚠️ Sherpa NCNN not available, falling back to device SpeechRecognizer")
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize Sherpa NCNN: ${e.message}", e)
        }
    }

    companion object {
        private const val SHERPA_MODEL_DIR = "sherpa-ncnn-sense-voice-zh-en-ja-ko-yue-float32-2025-09-09"
    }

//        val featConfig = getFeatureExtractorConfig(
//            sampleRate = 16000.0f,
//            featureDim = 80
//        )
//        //Please change the argument "type" if you use a different model
//        val modelConfig = getModelConfig(type = 1, useGPU = useGPU)!!
//        val decoderConfig = getDecoderConfig(method = "greedy_search", numActivePaths = 4)
//
//        val config = RecognizerConfig(
//            featConfig = featConfig,
//            modelConfig = modelConfig,
//            decoderConfig = decoderConfig,
//            enableEndpoint = true,
//            rule1MinTrailingSilence = 2.0f,
//            rule2MinTrailingSilence = 0.8f,
//            rule3MinUtteranceLength = 20.0f,
//        )
//
//        model = SherpaNcnn(
//            assetManager = application.assets,
//            config = config,
//        )
//    }
}
