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
import com.google.firebase.crashlytics.buildtools.reloc.org.apache.commons.io.output.ByteArrayOutputStream
import com.rokid.demoapp.SherpaNcnnAsr
import com.k2fsa.sherpa.ncnn.OfflineRecognizer
import java.io.File
import java.io.FileOutputStream
import kotlin.concurrent.thread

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

    @Volatile
    private var isRecording: Boolean = false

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
            textView.text = ""
            lastText = ""
            idx = 0

//            recordingThread = thread(true) {
            processSamples()
//            }

            Log.i(TAG, "Started recording")
        } else {
            isRecording = false
            audioRecord!!.stop()
            audioRecord!!.release()
            audioRecord = null
            recordButton.setText(R.string.start)
            isRecording = false
            recordingThread?.join()

            // Now it is safe:
//            model.reset(true)
            Log.i(TAG, "Stopped recording")
        }
    }

    fun loadMp4FromAssets(context: Context, assetName: String): File {
        val tempFile = File(context.cacheDir, assetName)
        context.assets.open(assetName).use { input ->
            FileOutputStream(tempFile).use { output ->
                input.copyTo(output)
            }
        }
        return tempFile
    }

    fun mp4ToPCMByteArray(mp4File: File): ByteArray {
        val extractor = MediaExtractor()
        extractor.setDataSource(mp4File.absolutePath)   // FIXED (File path)

        // Find the audio track
        var audioTrackIndex = -1
        for (i in 0 until extractor.trackCount) {
            val format = extractor.getTrackFormat(i)
            val mime = format.getString(MediaFormat.KEY_MIME)
            if (mime != null && mime.startsWith("audio/")) {
                audioTrackIndex = i
                break
            }
        }

        if (audioTrackIndex < 0) {
            throw IllegalArgumentException("No audio track found in MP4 file")
        }

        extractor.selectTrack(audioTrackIndex)
        val format = extractor.getTrackFormat(audioTrackIndex)
        val mime = format.getString(MediaFormat.KEY_MIME)!!

        // Decode AAC → PCM
        val codec = MediaCodec.createDecoderByType(mime)
        codec.configure(format, null, null, 0)
        codec.start()

        val pcmOutput = ByteArrayOutputStream()
        val bufferInfo = MediaCodec.BufferInfo()

        var sawInputEOS = false
        var sawOutputEOS = false

        while (!sawOutputEOS) {
            if (!sawInputEOS) {
                val inputBufferIndex = codec.dequeueInputBuffer(10000)
                if (inputBufferIndex >= 0) {
                    val inputBuffer = codec.getInputBuffer(inputBufferIndex)!!
                    val sampleSize = extractor.readSampleData(inputBuffer, 0)

                    if (sampleSize < 0) {
                        codec.queueInputBuffer(
                            inputBufferIndex,
                            0,
                            0,
                            0L,
                            MediaCodec.BUFFER_FLAG_END_OF_STREAM
                        )
                        sawInputEOS = true
                    } else {
                        codec.queueInputBuffer(
                            inputBufferIndex,
                            0,
                            sampleSize,
                            extractor.sampleTime,
                            0
                        )
                        extractor.advance()
                    }
                }
            }

            val outputBufferIndex = codec.dequeueOutputBuffer(bufferInfo, 10000)
            when {
                outputBufferIndex >= 0 -> {
                    val outputBuffer = codec.getOutputBuffer(outputBufferIndex)!!
                    val chunk = ByteArray(bufferInfo.size)
                    outputBuffer.get(chunk)
                    pcmOutput.write(chunk)
                    outputBuffer.clear()

                    codec.releaseOutputBuffer(outputBufferIndex, false)

                    if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                        sawOutputEOS = true
                    }
                }

                outputBufferIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    // Format changed (PCM format)
                }
            }
        }

        codec.stop()
        codec.release()
        extractor.release()

        return pcmOutput.toByteArray()
    }

    private fun processSamples() {
        val interval = 0.1
        val bufferSize = (interval * sampleRateInHz).toInt()
        val buffer = ShortArray(bufferSize)

        while (isRecording) {
            val ret = audioRecord?.read(buffer, 0, buffer.size)
            if (ret != null && ret > 0) {
                var text: String? = ""

                val mp4File = loadMp4FromAssets(this, "sample_audio.mp4")
                val samples = mp4ToPCMByteArray(mp4File)

                text = sherpaAsr?.recognize(samples)

                var displayText = lastText

                if (text != null && text.isNotBlank()) {
                    displayText = "${lastText}\n${idx}: $text"
                }

//                val isEndpoint = model.isEndpoint()
//                if (isEndpoint) {
//                    if (text != null && text.isNotBlank()) {
//                        lastText = displayText
//                        idx++
//                    }
//                    sherpaAsr?.cleanup()// Safe: because decoding loop above is completed
//                }

                sherpaAsr?.cleanup()// Safe: because decoding loop above is completed

                runOnUiThread {
                    textView.text = "Testing Sherpa NCNN\n$displayText"
                }
            }
        }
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
        private const val SHERPA_MODEL_DIR = "sherpa-ncnn-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09"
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
