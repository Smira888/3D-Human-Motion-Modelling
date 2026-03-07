using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;

namespace MotionPlex
{
    /// <summary>
    /// 2D joint input sent to the MotionPlex API.
    /// </summary>
    [Serializable]
    public class PoseInputDTO
    {
        public float[][][] pose_2d;
        public string task = "PE";
        public string text_label = "";
    }

    /// <summary>
    /// 3D motion output received from the MotionPlex API.
    /// </summary>
    [Serializable]
    public class MotionOutputDTO
    {
        public float[][][] joints_3d;
    }

    /// <summary>
    /// Text-to-motion request DTO.
    /// </summary>
    [Serializable]
    public class Text2MotionDTO
    {
        public string text_prompt;
        public int num_frames = 16;
    }

    /// <summary>
    /// Unity component that streams 3D motion from the MotionPlex REST API
    /// and applies it to an Animator-driven character rig.
    ///
    /// Assign <see cref="JointTransforms"/> in the Inspector, then call
    /// <see cref="FetchPrediction"/> or enable <see cref="autoStream"/> to
    /// continuously poll predictions.
    /// </summary>
    public class MotionReceiver : MonoBehaviour
    {
        [Header("API Settings")]
        [Tooltip("Base URL of the running MotionPlex server.")]
        public string serverUrl = "http://localhost:8000";

        [Tooltip("HiC task name (PE, MP_P, MR, etc.)")]
        public string task = "PE";

        [Tooltip("Stream predictions every N seconds (0 = manual only).")]
        public float pollIntervalSec = 0.1f;

        [Tooltip("If true, continuously poll the API.")]
        public bool autoStream = false;

        [Header("Character Rig")]
        [Tooltip("24 SMPL joint transforms in standard order.")]
        public Transform[] JointTransforms;

        [Tooltip("Scale factor (API returns metres; Unity uses metres too).")]
        public float scale = 1.0f;

        // ---------------------------------------------------------------
        // Private state
        // ---------------------------------------------------------------

        private float[][][] _lastJoints3D;
        private Coroutine _streamCoroutine;

        // ---------------------------------------------------------------
        // Unity lifecycle
        // ---------------------------------------------------------------

        private void Start()
        {
            if (autoStream)
                _streamCoroutine = StartCoroutine(StreamCoroutine());
        }

        private void OnDisable()
        {
            if (_streamCoroutine != null)
                StopCoroutine(_streamCoroutine);
        }

        // ---------------------------------------------------------------
        // Public API
        // ---------------------------------------------------------------

        /// <summary>
        /// Manually trigger a single prediction fetch for a 2D pose input.
        /// </summary>
        /// <param name="pose2D">Array of shape (F, J, 2).</param>
        public void FetchPrediction(float[][][] pose2D)
        {
            StartCoroutine(PostPrediction(pose2D));
        }

        /// <summary>
        /// Trigger a text-to-motion generation request.
        /// </summary>
        /// <param name="prompt">Natural language motion description.</param>
        /// <param name="numFrames">Number of frames to generate.</param>
        public void FetchTextToMotion(string prompt, int numFrames = 16)
        {
            StartCoroutine(PostText2Motion(prompt, numFrames));
        }

        // ---------------------------------------------------------------
        // Coroutines
        // ---------------------------------------------------------------

        private IEnumerator StreamCoroutine()
        {
            while (true)
            {
                // Build a dummy zero pose for demo — replace with real 2D input
                int F = 16, J = 24;
                float[][][] dummyPose = new float[F][][];
                for (int f = 0; f < F; f++)
                {
                    dummyPose[f] = new float[J][];
                    for (int j = 0; j < J; j++)
                        dummyPose[f][j] = new float[] { 0f, 0f };
                }
                yield return PostPrediction(dummyPose);
                yield return new WaitForSeconds(pollIntervalSec);
            }
        }

        private IEnumerator PostPrediction(float[][][] pose2D)
        {
            var dto   = new PoseInputDTO { pose_2d = pose2D, task = task };
            var json  = JsonUtility.ToJson(dto);
            var bytes = Encoding.UTF8.GetBytes(json);

            using var req = new UnityWebRequest(serverUrl + "/predict", "POST");
            req.uploadHandler   = new UploadHandlerRaw(bytes);
            req.downloadHandler = new DownloadHandlerBuffer();
            req.SetRequestHeader("Content-Type", "application/json");

            yield return req.SendWebRequest();

            if (req.result == UnityWebRequest.Result.Success)
            {
                var output = JsonUtility.FromJson<MotionOutputDTO>(req.downloadHandler.text);
                _lastJoints3D = output.joints_3d;
                ApplyJoints(_lastJoints3D);
            }
            else
            {
                Debug.LogWarning($"[MotionPlex] Prediction request failed: {req.error}");
            }
        }

        private IEnumerator PostText2Motion(string prompt, int numFrames)
        {
            var dto   = new Text2MotionDTO { text_prompt = prompt, num_frames = numFrames };
            var json  = JsonUtility.ToJson(dto);
            var bytes = Encoding.UTF8.GetBytes(json);

            using var req = new UnityWebRequest(serverUrl + "/text2motion", "POST");
            req.uploadHandler   = new UploadHandlerRaw(bytes);
            req.downloadHandler = new DownloadHandlerBuffer();
            req.SetRequestHeader("Content-Type", "application/json");

            yield return req.SendWebRequest();

            if (req.result == UnityWebRequest.Result.Success)
            {
                var output = JsonUtility.FromJson<MotionOutputDTO>(req.downloadHandler.text);
                _lastJoints3D = output.joints_3d;
                // Play back all frames with a coroutine
                StartCoroutine(PlaybackFrames(_lastJoints3D));
            }
            else
            {
                Debug.LogWarning($"[MotionPlex] Text2Motion request failed: {req.error}");
            }
        }

        private IEnumerator PlaybackFrames(float[][][] joints3D)
        {
            int F = joints3D.Length;
            for (int f = 0; f < F; f++)
            {
                ApplyFrame(joints3D[f]);
                yield return new WaitForSeconds(1.0f / 30.0f);  // 30 FPS playback
            }
        }

        // ---------------------------------------------------------------
        // Joint application helpers
        // ---------------------------------------------------------------

        /// <summary>Apply the last (most recent) frame of a predicted sequence.</summary>
        private void ApplyJoints(float[][][] joints3D)
        {
            if (joints3D == null || joints3D.Length == 0) return;
            ApplyFrame(joints3D[joints3D.Length - 1]);
        }

        /// <summary>Apply a single (J, 3) frame of joint positions to rig transforms.</summary>
        private void ApplyFrame(float[][] frame)
        {
            if (JointTransforms == null) return;
            int J = Mathf.Min(frame.Length, JointTransforms.Length);
            for (int j = 0; j < J; j++)
            {
                if (JointTransforms[j] == null) continue;
                // API returns (x, y, z) in metres; Unity uses (x, y, z) metres
                float x = frame[j][0] * scale;
                float y = frame[j][1] * scale;
                float z = frame[j][2] * scale;
                JointTransforms[j].localPosition = new Vector3(x, y, z);
            }
        }

        /// <summary>Return the most recently received joints, or null.</summary>
        public float[][][] GetLastJoints() => _lastJoints3D;
    }
}
