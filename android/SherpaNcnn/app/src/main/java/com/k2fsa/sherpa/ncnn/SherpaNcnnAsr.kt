package com.rokid.demoapp

import android.content.Context
import android.util.Log
import com.k2fsa.sherpa.ncnn.FeatureConfig
import com.k2fsa.sherpa.ncnn.OfflineModelConfig
import com.k2fsa.sherpa.ncnn.OfflineRecognizer
import com.k2fsa.sherpa.ncnn.OfflineRecognizerConfig
import com.k2fsa.sherpa.ncnn.OfflineSenseVoiceModelConfig
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Thin Kotlin wrapper around Sherpa-NCNN's managed [OfflineRecognizer] API. It is responsible for
 * turning Rokid PCM16 buffers into float samples, feeding them into a temporary [OfflineRecognizer]
 * stream, and returning the decoded text.
 */
class SherpaNcnnAsr {
    private val tag = "SherpaNcnnAsr"

    private var recognizer: OfflineRecognizer? = null

    /**
     * Initialize the recognizer using the model folder in assets.
     * @param modelPath Path under assets (e.g. "sherpa-ncnn-sense-voice-...").
     * @param language Language hint for sense-voice models ("auto", "zh", "en", etc.).
     */
    fun initialize(
        context: Context?,
        modelPath: String = DEFAULT_MODEL_PATH,
        language: String = DEFAULT_LANGUAGE,
    ): Boolean {
        if (context == null) {
            Log.e(tag, "Context is required to initialize Sherpa NCNN")
            return false
        }

        try {
            System.loadLibrary("sherpa-ncnn-jni")
            Log.d(tag, "Native lib loaded successfully")
        } catch (err: UnsatisfiedLinkError) {
            Log.e(tag, "Native lib failed: ${err.message}")
        }

        val assetManager = context.assets

        cleanup()

        return try {
            val config = buildRecognizerConfig(modelPath, language)
            recognizer = OfflineRecognizer(assetManager, config)  // safe now
            Log.i(tag, "Sherpa NCNN ready | model=$modelPath | language=$language")
            true
        } catch (err: Exception) {
            Log.e(tag, "Failed to initialize Sherpa NCNN: ${err.message}", err)
            false
        }
    }

    fun isAvailable(): Boolean = recognizer != null

    /**
     * Decode a buffer of PCM16 audio from the Rokid glasses into text.
     * Creates a temporary stream for each invocation (mirroring the sample).
     */
    fun recognize(audioData: ByteArray, codecType: Int = 1): String? {
        val localRecognizer = recognizer
        if (localRecognizer == null) {
            Log.w(tag, "Sherpa NCNN not initialized; call initialize() first")
            return null
        }

        val samples = preprocessAudio(audioData, codecType)
        if (samples.isEmpty()) return null

        val stream = localRecognizer.createStream()
        return try {
            stream.acceptWaveform(samples, DEFAULT_SAMPLE_RATE)
            localRecognizer.decode(stream)
            val result = localRecognizer.getResult(stream)
            Log.d("PCM", "Voice present = ${result}")
            result.text.takeIf { it.isNotBlank() }?.also {
                Log.d(
                    tag,
                    "Sherpa transcription (lang=${result.lang}, emotion=${result.emotion}, event=${result.event}): $it",
                )
            }
        } catch (err: Exception) {
            Log.e(tag, "Sherpa decode failed: ${err.message}", err)
            null
        } finally {
            stream.release()
        }
    }

    fun cleanup() {
        recognizer?.release()
        recognizer = null
    }

    private fun buildRecognizerConfig(
        modelPath: String,
        language: String,
    ): OfflineRecognizerConfig {
        val senseVoice = OfflineSenseVoiceModelConfig(
            modelDir = modelPath,
            language = language,
            useInverseTextNormalization = true,
        )

        val modelConfig = OfflineModelConfig(
            senseVoice = senseVoice,
            numThreads = DEFAULT_NUM_THREADS,
            debug = false,
            tokens = "$modelPath/tokens.txt",
        )

        return OfflineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = DEFAULT_SAMPLE_RATE),
            modelConfig = modelConfig,
            decodingMethod = DEFAULT_DECODING_METHOD,
            blankPenalty = 0.0f,
        )
    }

    private fun preprocessAudio(audioData: ByteArray, codecType: Int): FloatArray {
        if (codecType != 1) {
            Log.w(tag, "Codec $codecType not explicitly supported; attempting PCM16 conversion")
        }
        return convertPcm16ToFloat(audioData)
    }

    private fun convertPcm16ToFloat(pcmData: ByteArray): FloatArray {
        if (pcmData.isEmpty()) return floatArrayOf()
        val buffer = ByteBuffer.wrap(pcmData).order(ByteOrder.LITTLE_ENDIAN)
        val floats = FloatArray(pcmData.size / 2)
        var i = 0
        while (buffer.hasRemaining() && i < floats.size) {
            val sample = buffer.short.toFloat()
            floats[i++] = sample / Short.MAX_VALUE
        }
        return floats
    }

    companion object {
        private const val DEFAULT_MODEL_PATH =
            "sherpa-ncnn-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09"
        private const val DEFAULT_LANGUAGE = "auto"
        private const val DEFAULT_SAMPLE_RATE = 16000
        private const val DEFAULT_DECODING_METHOD = "greedy_search"
        private const val DEFAULT_NUM_THREADS = 2
    }
}

