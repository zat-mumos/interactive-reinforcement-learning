// VRMultimodalReward.cs

using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR;
using UnityEngine.Events;
using UnityEngine.Windows.Speech;
using UnityEngine.InputSystem;
using Utilities;

namespace Managers.Reward
{
    // Experiment 3: VR human gives rewards using buttons + voice + head gestures

    public class VRMultimodalReward : MonoBehaviour, IRewardProvider
    {
        [Header("Reward Values")]
        public float buttonReward = 1f;
        public float buttonPenalty = -1f;
        public float voiceReward = 0.75f;
        public float voicePenalty = -0.75f;
        public float nodReward = 0.5f;
        public float shakePenalty = -0.5f;

        [Header("Timing")]
        public float cooldownSeconds = 0.8f;
        public float gestureWindowSeconds = 1.2f;

        [Header("VR Input Actions")]
        [Tooltip("Right controller grip = positive reward")]
        public InputActionReference rewardPlusAction;

        [Tooltip("Left controller grip = negative reward")]
        public InputActionReference rewardMinusAction;

        [Header("Keyboard Fallback (Editor)")]
        public KeyCode rewardPlusKey = KeyCode.UpArrow;
        public KeyCode rewardMinusKey = KeyCode.DownArrow;

        [Header("References")]
        public Transform headTransform; // Assign XR Camera in inspector

        public bool IsEnabled { get; set; } = true;
        public UnityEvent<float> OnReward { get; } = new UnityEvent<float>();

        // Voice keywords
        private string[] goodWords = { "good", "yes", "great", "nice", "perfect" };
        private string[] badWords = { "bad", "no", "wrong", "incorrect", "stop" };

        // Gesture detection
        private float lastRewardTime = -999f;
        private bool trackingGesture;
        private float gestureStartTime;
        private float upMovement, downMovement, leftMovement, rightMovement;
        private Vector3 lastHeadRotation;

        // Speech recognizer
        private KeywordRecognizer keywordRecognizer;

        private void OnEnable()
        {
            // Enable Input Actions
            rewardPlusAction?.action.Enable();
            rewardMinusAction?.action.Enable();
        }

        private void OnDisable()
        {
            // Disable Input Actions
            if (rewardPlusAction != null) rewardPlusAction.action.Disable();
            if (rewardMinusAction != null) rewardMinusAction.action.Disable();
        }

        private void Start()
        {
            SetupHeadTracking();
            SetupVoiceRecognition();
        }

        private void SetupHeadTracking()
        {
            if (headTransform == null)
            {
                var xrOrigin = FindFirstObjectByType<Unity.XR.CoreUtils.XROrigin>();
                if (xrOrigin != null)
                    headTransform = xrOrigin.Camera.transform;
            }

            if (headTransform != null)
                lastHeadRotation = headTransform.eulerAngles;
        }

        private void SetupVoiceRecognition()
        {
            var allWords = new List<string>();
            allWords.AddRange(goodWords);
            allWords.AddRange(badWords);

            if (allWords.Count > 0)
            {
                keywordRecognizer = new KeywordRecognizer(allWords.ToArray());
                keywordRecognizer.OnPhraseRecognized += OnVoiceCommand;
                keywordRecognizer.Start();
                Debug.Log($"[VR] Voice recognition ready - {allWords.Count} words");
            }
        }

        private void OnVoiceCommand(PhraseRecognizedEventArgs args)
        {
            if (!IsEnabled) return;
            if (Time.time - lastRewardTime < cooldownSeconds) return;

            string text = args.text.ToLower();
            float reward = 0;

            foreach (string word in goodWords)
                if (text.Contains(word))
                {
                    reward = voiceReward;
                    break;
                }

            foreach (string word in badWords)
                if (text.Contains(word))
                {
                    reward = voicePenalty;
                    break;
                }

            if (reward != 0)
            {
                lastRewardTime = Time.time;
                FeedbackLogger.Add("Voice", reward);
                OnReward?.Invoke(reward);
                Debug.Log($"[VR-Voice] {reward:+#;-#;0} - '{text}'");
            }
        }

        private void Update()  // Changed from FixedUpdate to Update for input
        {
            if (!IsEnabled) return;

            CheckButtons();
            CheckHeadGesture();
        }

        private void CheckButtons()
        {
            bool goodPressed = false;
            bool badPressed = false;

            // Input System - Grip buttons
            if (rewardPlusAction != null)
                goodPressed = rewardPlusAction.action.WasPressedThisFrame();

            if (rewardMinusAction != null)
                badPressed = rewardMinusAction.action.WasPressedThisFrame();

            // Keyboard fallback for testing
            if (Input.GetKeyDown(rewardPlusKey))
                goodPressed = true;
            if (Input.GetKeyDown(rewardMinusKey))
                badPressed = true;

            if (goodPressed && Time.time - lastRewardTime >= cooldownSeconds)
            {
                lastRewardTime = Time.time;
                FeedbackLogger.Add("Button", buttonReward);
                OnReward?.Invoke(buttonReward);
                Debug.Log($"[VR-Button] +{buttonReward}");
            }
            else if (badPressed && Time.time - lastRewardTime >= cooldownSeconds)
            {
                lastRewardTime = Time.time;
                FeedbackLogger.Add("Button", buttonPenalty);
                OnReward?.Invoke(buttonPenalty);
                Debug.Log($"[VR-Button] {buttonPenalty}");
            }
        }

        private void CheckHeadGesture()
        {
            if (headTransform == null) return;

            Vector3 current = headTransform.eulerAngles;
            float deltaX = Mathf.DeltaAngle(lastHeadRotation.x, current.x);
            float deltaY = Mathf.DeltaAngle(lastHeadRotation.y, current.y);

            if (!trackingGesture)
            {
                if (Mathf.Abs(deltaX) > 10f || Mathf.Abs(deltaY) > 10f)
                {
                    trackingGesture = true;
                    gestureStartTime = Time.time;
                    upMovement = downMovement = leftMovement = rightMovement = 0;
                }
            }
            else
            {
                if (deltaX > 0) upMovement += deltaX;
                else downMovement += Mathf.Abs(deltaX);

                if (deltaY > 0) rightMovement += deltaY;
                else leftMovement += Mathf.Abs(deltaY);

                if (Time.time - gestureStartTime > gestureWindowSeconds)
                {
                    ApplyGestureReward();
                    trackingGesture = false;
                }
            }

            lastHeadRotation = current;
        }

        private void ApplyGestureReward()
        {
            if (Time.time - lastRewardTime < cooldownSeconds) return;

            bool isNod = (upMovement > 10f && downMovement > 10f);
            bool isShake = (leftMovement > 10f && rightMovement > 10f) ||
                           (rightMovement > 10f && leftMovement > 10f);

            if (isNod)
            {
                lastRewardTime = Time.time;
                FeedbackLogger.Add("Gesture:Nod", nodReward);
                OnReward?.Invoke(nodReward);
                Debug.Log($"[VR-Gesture] Nod +{nodReward}");
            }
            else if (isShake)
            {
                lastRewardTime = Time.time;
                FeedbackLogger.Add("Gesture:Shake", shakePenalty);
                OnReward?.Invoke(shakePenalty);
                Debug.Log($"[VR-Gesture] Shake {shakePenalty}");
            }
        }

        public void Reset()
        {
            lastRewardTime = -999f;
            trackingGesture = false;

            if (keywordRecognizer != null && keywordRecognizer.IsRunning)
            {
                keywordRecognizer.Stop();
                keywordRecognizer.Start();
            }
        }

        private void OnDestroy()
        {
            if (keywordRecognizer != null)
            {
                if (keywordRecognizer.IsRunning)
                    keywordRecognizer.Stop();
                keywordRecognizer.Dispose();
            }
        }
    }
}