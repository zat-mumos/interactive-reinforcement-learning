// VRMultimodalReward.cs
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR;
using UnityEngine.Events;
using UnityEngine.Windows.Speech;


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
        
        // XR controller buttons
        private InputDevice leftController, rightController;
        
        private void Start()
        {
            SetupHeadTracking();
            SetupVoiceRecognition();
            SetupXRControllers();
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
            // Combine all keywords
            List<string> allWords = new List<string>();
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
        
        private void SetupXRControllers()
        {
            var devices = new List<InputDevice>();
            InputDevices.GetDevices(devices);
            
            foreach (var device in devices)
            {
                if (device.characteristics.HasFlag(InputDeviceCharacteristics.Left))
                    leftController = device;
                if (device.characteristics.HasFlag(InputDeviceCharacteristics.Right))
                    rightController = device;
            }
        }
        
        private void OnVoiceCommand(PhraseRecognizedEventArgs args)
        {
            if (!IsEnabled) return;
            if (Time.time - lastRewardTime < cooldownSeconds) return;
            
            string text = args.text.ToLower();
            float reward = 0;
            
            // Check for good words
            foreach (string word in goodWords)
            {
                if (text.Contains(word))
                {
                    reward = voiceReward;
                    break;
                }
            }
            
            // Check for bad words
            foreach (string word in badWords)
            {
                if (text.Contains(word))
                {
                    reward = voicePenalty;
                    break;
                }
            }
            
            if (reward != 0)
            {
                lastRewardTime = Time.time;
                OnReward?.Invoke(reward);
                Debug.Log($"[VR-Voice] {reward:+#;-#;0} - '{text}'");
            }
        }
        
        private void Update()
        {
            if (!IsEnabled) return;
            
            CheckButtons();
            CheckHeadGesture();
        }
        
        private void CheckButtons()
        {
            // Keyboard buttons
            bool goodPressed = Input.GetKeyDown(KeyCode.UpArrow);
            bool badPressed = Input.GetKeyDown(KeyCode.DownArrow);
            
            // XR controller buttons
            if (leftController.isValid || rightController.isValid)
            {
                leftController.TryGetFeatureValue(CommonUsages.primaryButton, out bool leftA);
                rightController.TryGetFeatureValue(CommonUsages.primaryButton, out bool rightA);
                goodPressed = goodPressed || leftA || rightA;
                
                leftController.TryGetFeatureValue(CommonUsages.secondaryButton, out bool leftB);
                rightController.TryGetFeatureValue(CommonUsages.secondaryButton, out bool rightB);
                badPressed = badPressed || leftB || rightB;
            }
            
            if (goodPressed && Time.time - lastRewardTime >= cooldownSeconds)
            {
                lastRewardTime = Time.time;
                OnReward?.Invoke(buttonReward);
                Debug.Log($"[VR-Button] +{buttonReward}");
            }
            else if (badPressed && Time.time - lastRewardTime >= cooldownSeconds)
            {
                lastRewardTime = Time.time;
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
                // Start tracking if head moves significantly
                if (Mathf.Abs(deltaX) > 10f || Mathf.Abs(deltaY) > 10f)
                {
                    trackingGesture = true;
                    gestureStartTime = Time.time;
                    upMovement = downMovement = leftMovement = rightMovement = 0;
                }
            }
            else
            {
                // Track movement direction
                if (deltaX > 0) upMovement += deltaX;
                else downMovement += Mathf.Abs(deltaX);
                
                if (deltaY > 0) rightMovement += deltaY;
                else leftMovement += Mathf.Abs(deltaY);
                
                // Check if gesture completed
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
            
            bool isNod = (upMovement > 15f && downMovement > 10f);
            bool isShake = (leftMovement > 15f && rightMovement > 10f) || 
                          (rightMovement > 15f && leftMovement > 10f);
            
            if (isNod)
            {
                lastRewardTime = Time.time;
                OnReward?.Invoke(nodReward);
                Debug.Log($"[VR-Gesture] Nod +{nodReward}");
            }
            else if (isShake)
            {
                lastRewardTime = Time.time;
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