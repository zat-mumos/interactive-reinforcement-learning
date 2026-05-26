// VRMultimodalReward.cs

using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Events;
using UnityEngine.Windows.Speech;
using UnityEngine.InputSystem;
using Utilities;

namespace Managers.Reward
{
    // Experiment 3: VR human gives rewards using buttons + voice + head gestures

    public class VRMultimodalReward : MonoBehaviour, IRewardProvider
    {
        // ─────────────────────────────────────────────────────────────
        // Inspector fields
        // ─────────────────────────────────────────────────────────────

        [Header("Reward Values")]
        public float buttonReward = 1.00f;
        public float buttonPenalty = -1.00f;
        public float voiceReward = 0.75f;
        public float voicePenalty = -0.75f;
        public float nodReward = 0.50f;
        public float shakePenalty = -0.50f;

        [Header("Timing")]
        [Tooltip("Minimum seconds between any two reward events (all modalities share this).")]
        public float cooldownSeconds = 0.8f;

        [Header("VR Input Actions")]
        [Tooltip("Right controller grip = positive reward")]
        public InputActionReference rewardPlusAction;

        [Tooltip("Left controller grip = negative reward")]
        public InputActionReference rewardMinusAction;

        [Header("Keyboard Fallback (Editor / Desktop Testing)")]
        public KeyCode rewardPlusKey = KeyCode.UpArrow;
        public KeyCode rewardMinusKey = KeyCode.DownArrow;

        [Header("References")]
        [Tooltip("Assign the XR Camera transform here, or leave empty to auto-find XROrigin.")]
        public Transform headTransform;

        // ── Gesture sensitivity ──────────────────────────────────────

        [Header("Gesture Detection – Sensitivity")]
        [Tooltip("Angular speed (deg/s) a head movement must exceed to be counted as intentional.")]
        public float gestureVelocityThreshold = 40f;

        [Tooltip("Peak angular speed (deg/s) that must be reached at least once during the gesture.")]
        public float minimumPeakVelocity = 60f;

        [Tooltip("Number of direction reversals required to confirm a nod or shake. " +
                 "A single nod = 2 reversals (down→up→down or up→down→up).")]
        public int requiredReversals = 2;

        [Tooltip("Maximum seconds within which all reversals must occur.")]
        public float gestureWindowSeconds = 1.4f;

        [Tooltip("Seconds to ignore head movement after a gesture fires (prevents double-triggers).")]
        public float gestureCooldownSeconds = 0.6f;

        // ─────────────────────────────────────────────────────────────
        // IRewardProvider
        // ─────────────────────────────────────────────────────────────

        public bool IsEnabled { get; set; } = true;
        public UnityEvent<float> OnReward { get; } = new UnityEvent<float>();

        // ─────────────────────────────────────────────────────────────
        // Private state
        // ─────────────────────────────────────────────────────────────

        // Voice
        private readonly string[] _goodWords = { "good", "yes", "great", "nice", "perfect" };
        private readonly string[] _badWords = { "bad", "no", "wrong", "incorrect", "stop" };
        private KeywordRecognizer _keywordRecognizer;

        // Shared cooldown
        private float _lastRewardTime = -999f;

        // Head tracking
        private Vector3 _lastHeadEuler;

        // Per-axis gesture state
        private GestureAxisState _pitchState; // nod  (X rotation)
        private GestureAxisState _yawState;   // shake (Y rotation)

        // ─────────────────────────────────────────────────────────────
        // Gesture axis state struct
        // ─────────────────────────────────────────────────────────────

        /// <summary>
        /// Tracks ongoing gesture detection for a single rotational axis.
        /// </summary>
        private struct GestureAxisState
        {
            /// <summary>Is a gesture sequence currently being tracked?</summary>
            public bool Active;

            /// <summary>Sign of the last velocity sample that exceeded the deadzone.</summary>
            public float LastSign;

            /// <summary>Highest angular speed seen during this gesture window.</summary>
            public float PeakVelocity;

            /// <summary>Number of direction reversals counted so far.</summary>
            public int Reversals;

            /// <summary>Time the current window opened.</summary>
            public float WindowStartTime;

            /// <summary>Time of the most recent reversal (used for internal timeout).</summary>
            public float LastReversalTime;

            /// <summary>Reset all fields to defaults.</summary>
            public void Clear() => this = default;
        }

        // ─────────────────────────────────────────────────────────────
        // Unity lifecycle
        // ─────────────────────────────────────────────────────────────

        private void OnEnable()
        {
            rewardPlusAction?.action.Enable();
            rewardMinusAction?.action.Enable();
        }

        private void OnDisable()
        {
            rewardPlusAction?.action.Disable();
            rewardMinusAction?.action.Disable();
        }

        private void Start()
        {
            SetupHeadTracking();
            SetupVoiceRecognition();
        }

        private void Update()
        {
            if (!IsEnabled) return;

            CheckButtons();
            CheckHeadGesture();
        }

        private void OnDestroy()
        {
            TearDownVoiceRecognition();
        }

        // ─────────────────────────────────────────────────────────────
        // Setup helpers
        // ─────────────────────────────────────────────────────────────

        private void SetupHeadTracking()
        {
            if (headTransform == null)
            {
                var xrOrigin = FindFirstObjectByType<Unity.XR.CoreUtils.XROrigin>();
                if (xrOrigin != null)
                    headTransform = xrOrigin.Camera.transform;
            }

            if (headTransform != null)
                _lastHeadEuler = headTransform.eulerAngles;
            else
                Debug.LogWarning("[VRMultimodalReward] No head transform found – gesture detection disabled.");
        }

        private void SetupVoiceRecognition()
        {
            var allWords = new List<string>(_goodWords);
            allWords.AddRange(_badWords);

            try
            {
                _keywordRecognizer = new KeywordRecognizer(allWords.ToArray());
                _keywordRecognizer.OnPhraseRecognized += OnVoiceCommand;
                _keywordRecognizer.Start();
                Debug.Log($"[VR] Voice recognition started with {allWords.Count} keywords.");
            }
            catch (System.Exception ex)
            {
                Debug.LogWarning($"[VR] Voice recognition failed to start: {ex.Message}");
            }
        }

        private void TearDownVoiceRecognition()
        {
            if (_keywordRecognizer == null) return;

            if (_keywordRecognizer.IsRunning)
                _keywordRecognizer.Stop();

            _keywordRecognizer.OnPhraseRecognized -= OnVoiceCommand;
            _keywordRecognizer.Dispose();
            _keywordRecognizer = null;
        }

        // ─────────────────────────────────────────────────────────────
        // Button / keyboard input
        // ─────────────────────────────────────────────────────────────

        private void CheckButtons()
        {
            bool good = false;
            bool bad = false;

            // New Input System (VR controllers)
            if (rewardPlusAction != null) good |= rewardPlusAction.action.WasPressedThisFrame();
            if (rewardMinusAction != null) bad |= rewardMinusAction.action.WasPressedThisFrame();

            // Legacy Input / keyboard fallback
            if (Input.GetKeyDown(rewardPlusKey)) good = true;
            if (Input.GetKeyDown(rewardMinusKey)) bad = true;

            if (good) TryFireReward(buttonReward, "Button");
            else if (bad) TryFireReward(buttonPenalty, "Button");
        }

        // ─────────────────────────────────────────────────────────────
        // Voice input
        // ─────────────────────────────────────────────────────────────

        private void OnVoiceCommand(PhraseRecognizedEventArgs args)
        {
            if (!IsEnabled) return;

            string text = args.text.ToLower();

            foreach (string word in _goodWords)
            {
                if (text.Contains(word))
                {
                    TryFireReward(voiceReward, $"Voice:'{text}'");
                    return;
                }
            }

            foreach (string word in _badWords)
            {
                if (text.Contains(word))
                {
                    TryFireReward(voicePenalty, $"Voice:'{text}'");
                    return;
                }
            }
        }

        // ─────────────────────────────────────────────────────────────
        // Head gesture detection
        // ─────────────────────────────────────────────────────────────

        private void CheckHeadGesture()
        {
            if (headTransform == null) return;

            float dt = Time.deltaTime;
            if (dt <= Mathf.Epsilon)
            {
                _lastHeadEuler = headTransform.eulerAngles;
                return;
            }

            Vector3 current = headTransform.eulerAngles;

            // DeltaAngle handles the 0 ↔ 360 wrap correctly.
            float pitchDelta = Mathf.DeltaAngle(_lastHeadEuler.x, current.x); // nod
            float yawDelta = Mathf.DeltaAngle(_lastHeadEuler.y, current.y); // shake

            float pitchVel = pitchDelta / dt;
            float yawVel = yawDelta / dt;

            ProcessAxis(pitchVel, ref _pitchState, isNod: true);
            ProcessAxis(yawVel, ref _yawState, isNod: false);

            _lastHeadEuler = current;
        }

        /// <summary>
        /// Velocity-based direction-reversal detector for one rotational axis.
        ///
        /// A nod or shake is confirmed when the axis changes direction
        /// <see cref="requiredReversals"/> times within <see cref="gestureWindowSeconds"/>,
        /// AND the peak angular speed reached <see cref="minimumPeakVelocity"/>.
        ///
        /// Advantages over the previous accumulation approach:
        ///  • Works for slow AND fast gestures.
        ///  • Not tricked by sustained off-axis drift.
        ///  • Self-healing: resets on timeout rather than leaving stale buckets.
        /// </summary>
        private void ProcessAxis(float velocity, ref GestureAxisState s, bool isNod)
        {
            bool moving = Mathf.Abs(velocity) >= gestureVelocityThreshold;

            // Not moving fast enough
            if (!moving)
            {
                // Allow a brief pause mid-gesture without resetting.
                // If we have been idle too long, abandon the window.
                if (s.Active && Time.time - s.LastReversalTime > gestureWindowSeconds * 0.5f)
                    s.Clear();

                return;
            }

            float sign = Mathf.Sign(velocity);

            // Start a new gesture window
            if (!s.Active)
            {
                s.Active = true;
                s.WindowStartTime = Time.time;
                s.LastReversalTime = Time.time;
                s.LastSign = sign;
                s.Reversals = 0;
                s.PeakVelocity = Mathf.Abs(velocity);
                return;
            }

            // Update peak speed
            s.PeakVelocity = Mathf.Max(s.PeakVelocity, Mathf.Abs(velocity));

            // Check for window expiry
            if (Time.time - s.WindowStartTime > gestureWindowSeconds)
            {
                s.Clear();
                return;
            }

            // Detect a direction reversal
            if (sign != s.LastSign)
            {
                s.Reversals++;
                s.LastSign = sign;
                s.LastReversalTime = Time.time;
            }

            //Check for completed gesture
            if (s.Reversals >= requiredReversals)
            {
                if (s.PeakVelocity >= minimumPeakVelocity)
                {
                    string label = isNod ? "Gesture:Nod" : "Gesture:Shake";
                    float value = isNod ? nodReward : shakePenalty;
                    TryFireReward(value, label);
                }

                // Always clear after a complete gesture to prevent re-triggering.
                s.Clear();
            }
        }

        // Shared reward dispatch

        /// <summary>
        /// Fires a reward if the shared cooldown has elapsed.
        /// All modalities funnel through here.
        /// </summary>
        private void TryFireReward(float value, string source)
        {
            if (!IsEnabled) return;
            if (Time.time - _lastRewardTime < cooldownSeconds) return;

            _lastRewardTime = Time.time;
            FeedbackLogger.Add(source, value);
            OnReward?.Invoke(value);
            Debug.Log($"[VRReward] {source} → {value:+0.##;-0.##;0}");
        }

        // Public API

        /// <summary>
        /// Resets all internal state and restarts voice recognition.
        /// Call this between episodes / trials.
        /// </summary>
        public void Reset()
        {
            _lastRewardTime = -999f;
            _pitchState.Clear();
            _yawState.Clear();

            if (_keywordRecognizer != null && _keywordRecognizer.IsRunning)
            {
                _keywordRecognizer.Stop();
                _keywordRecognizer.Start();
            }

            Debug.Log("[VRReward] Reset complete.");
        }

#if UNITY_EDITOR
        // Editor debug helpers

        [Header("Debug (Editor Only)")]
        [Tooltip("Log angular velocity every frame to help tune thresholds.")]
        public bool debugLogVelocity = false;

        private void OnGUI()
        {
            if (!debugLogVelocity || headTransform == null) return;

            float dt = Time.deltaTime;
            if (dt <= Mathf.Epsilon) return;

            Vector3 cur = headTransform.eulerAngles;
            float pv = Mathf.DeltaAngle(_lastHeadEuler.x, cur.x) / dt;
            float yv = Mathf.DeltaAngle(_lastHeadEuler.y, cur.y) / dt;

            GUILayout.BeginArea(new Rect(10, 10, 340, 120));
            GUILayout.Label($"<b>[VRReward Debug]</b>");
            GUILayout.Label($"Pitch vel (nod):   {pv:+000.0;-000.0;000.0} deg/s  " +
                            $"rev={_pitchState.Reversals}  peak={_pitchState.PeakVelocity:000.0}");
            GUILayout.Label($"Yaw vel (shake): {yv:+000.0;-000.0;000.0} deg/s  " +
                            $"rev={_yawState.Reversals}  peak={_yawState.PeakVelocity:000.0}");
            GUILayout.Label($"Cooldown remaining: " +
                            $"{Mathf.Max(0, cooldownSeconds - (Time.time - _lastRewardTime)):0.00}s");
            GUILayout.EndArea();
        }
#endif
    }
}