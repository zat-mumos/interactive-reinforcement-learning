using Agents;
using Agents.Human;
using Agents.NPC;
using Agents.Robot;
using Tasks;
using UnityEngine;

namespace Managers
{
    /// <summary>
    /// Central coordinator for a training episode.
    ///
    /// Responsibilities:
    ///   1. Find Pepper and the human agent (NPC or VR player) at startup.
    ///   2. Forward the ML agent's chosen action to PepperController.
    ///   3. Evaluate and assign rewards based on task–action matching (non-VR only).
    ///   4. Reset the scene at the start of every episode.
    ///   5. Expose body-signal observations (wrist height, wrist-to-core distance,
    ///      body orientation, gaze direction) for the RL policy.
    ///
    /// VR vs NPC mode is handled transparently through the IHumanAgent interface —
    /// no if/else branching on mode is needed outside of the reward block.
    /// </summary>
    public class CommunicationManager : MonoBehaviour
    {
        // Inspector
        [Header("Agent References")] [SerializeField]
        private PepperController pepperController;

        [SerializeField] private PepperAgent pepperAgent;

        [Header("Interaction Settings")] [SerializeField]
        private float interactionDistanceThreshold = 3f;

        [SerializeField] private float handshakeCooldown = 3f;

        [Header("Reward Settings")] [SerializeField]
        private float keyboardRewardAmount = 1f;

        private float currentFeedback = 0.0f;

        // Body-Tracking References
        // wristBone: the human's dominant wrist bone / XR hand transform
        // bodyCoreBone: hip / pelvis / centre-of-mass transform
        // headOrGazeBone: head bone or camera transform used for gaze direction
        [Header("Body Tracking")]
        [Tooltip("Wrist bone of the human agent (NPC rig or XR hand anchor).")]
        [SerializeField] private Transform wristBone;

        [Tooltip("Core / hip bone of the human agent (NPC rig or XR origin hip).")]
        [SerializeField] private Transform bodyCoreBone;

        [Tooltip("Head bone or Main Camera transform used to derive gaze direction.")]
        [SerializeField] private Transform headOrGazeBone;

        [Tooltip("World-space reference height for 'floor level' (usually 0).")]
        [SerializeField] private float floorHeight = 0f;

        [Tooltip("Max expected wrist height above floor for normalisation (metres).")]
        [SerializeField] private float maxWristHeight = 2.5f;

        [Tooltip("Max expected wrist-to-core distance for normalisation (metres).")]
        [SerializeField] private float maxWristCoreDistance = 1.5f;

        [Header("Debug")] [SerializeField] private bool logInteractions = true;

        // Runtime state
        private IHumanAgent humanAgent; // NPC or VR player — same interface
        private bool isVRMode;

        private bool isHandshakeInProgress;
        private bool canHandshake = true;

        // Reward gate: only reward the first correct action per task event.
        private int lastRewardedTaskId = -1;
        private NPCController.NPCState lastRewardedNPCState = NPCController.NPCState.Idle;
        private bool taskRewardedThisEvent;

        // Saved transforms for episode reset
        private Vector3 initialPepperPosition;
        private Quaternion initialPepperRotation;
        private Vector3 initialNPCPosition;
        private Quaternion initialNPCRotation;

        private int totalTasksPerformed;

        // ── Public accessors (read by PepperAgent for observations) ───────────
        public PepperController.PepperState CurrentPepperState =>
            pepperController != null ? pepperController.CurrentState : PepperController.PepperState.Idle;

        public NPCController.NPCState CurrentNPCState =>
            humanAgent?.CurrentState ?? NPCController.NPCState.Idle;

        // Kept for internal reward logic — NOT sent to the RL policy any more.
        public int CurrentNPCTaskId =>
            humanAgent?.CurrentTask?.id ?? 0;

        public float CurrentDistance => DistanceBetweenAgents();
        public float CurrentFeedback => currentFeedback;

        public bool IsHandshakeInProgress => isHandshakeInProgress;
        public bool CanHandshake => canHandshake;
        public bool IsVRMode => isVRMode;

        public PepperAgent PepperAgent => pepperAgent;
        public PepperController PepperController => pepperController;

        // The human's Transform — used for relative-position observations
        public Transform HumanTransform => humanAgent?.Transform;

        // Body-signal observations (consumed by PepperAgent.CollectObservations) ──
        
        // Wrist height above the floor, normalised to [0, 1].
        // Falls back to 0 when the wrist bone is not assigned.
        public float WristHeight =>
            wristBone != null
                ? Mathf.Clamp01((wristBone.position.y - floorHeight) / maxWristHeight)
                : 0f;


        // Distance from the wrist to the body core, normalised to [0, 1].
        // Falls back to 0 when either bone is not assigned.
        public float WristToCoreDistance =>
            wristBone != null && bodyCoreBone != null
                ? Mathf.Clamp01(
                    Vector3.Distance(wristBone.position, bodyCoreBone.position)
                    / maxWristCoreDistance)
                : 0f;


        // Body forward direction relative to Pepper, expressed as a signed angle
        // in [-1, 1] (normalised from [-180°, 180°]).
        // Falls back to 0 when references are unavailable.
        public float BodyOrientation
        {
            get
            {
                if (humanAgent?.Transform == null || pepperController == null) return 0f;

                Vector3 humanForward = humanAgent.Transform.forward;
                Vector3 toPepper = (pepperController.transform.position
                                    - humanAgent.Transform.position).normalized;

                // Signed angle: positive when the human faces Pepper, negative when away.
                float angle = Vector3.SignedAngle(humanForward, toPepper, Vector3.up);
                return Mathf.Clamp(angle / 180f, -1f, 1f);
            }
        }

 
        // Gaze (head) direction relative to Pepper, expressed as a signed angle
        // in [-1, 1] (normalised from [-180°, 180°]).
        // Positive  → human is looking towards Pepper.
        // Falls back to BodyOrientation when the head bone is not assigned.
        public float GazeDirection
        {
            get
            {
                if (pepperController == null) return 0f;

                Transform gazeSource = headOrGazeBone ?? humanAgent?.Transform;
                if (gazeSource == null) return 0f;

                Vector3 gazeForward = gazeSource.forward;
                Vector3 toPepper = (pepperController.transform.position
                                    - gazeSource.position).normalized;

                float angle = Vector3.SignedAngle(gazeForward, toPepper, Vector3.up);
                return Mathf.Clamp(angle / 180f, -1f, 1f);
            }
        }

        // Unity lifecycle
        private void Awake()
        {
            // Cache initial transforms for episode reset
            if (pepperController != null)
            {
                initialPepperPosition = pepperController.transform.position;
                initialPepperRotation = pepperController.transform.rotation;
            }
        }

        private void Start()
        {
            AutoFillReferences();
            SetupHumanAgent();
            SubscribeToPepperEvents();

            if (pepperAgent != null)
                pepperAgent.SetCommunicationManager(this);

            totalTasksPerformed = 0;
        }

        private void OnDestroy()
        {
            UnsubscribeFromPepperEvents();
            UnsubscribeFromHumanEvents();
        }

        private void Update()
        {
            // Non-VR keyboard shortcuts for manual testing / heuristic mode
            if (!isVRMode)
                HandleDebugKeys();
        }

        // Setup 
        private void AutoFillReferences()
        {
            if (pepperController == null)
                pepperController = FindFirstObjectByType<PepperController>();

            if (pepperAgent == null)
                pepperAgent = FindFirstObjectByType<PepperAgent>();
        }

        private void SetupHumanAgent()
        {
            // VR player takes priority; fall back to NPC
            var vrPerson = FindFirstObjectByType<VRPersonController>();
            if (vrPerson != null)
            {
                isVRMode = true;
                humanAgent = vrPerson;
                vrPerson.SetPepperAgent(pepperAgent); // so VR player can give rewards
                Debug.Log("[CommManager] VR mode — automated rewards disabled.");
            }
            else
            {
                var npc = FindFirstObjectByType<NPCController>();
                if (npc != null)
                {
                    isVRMode = false;
                    humanAgent = npc;

                    initialNPCPosition = npc.transform.position;
                    initialNPCRotation = npc.transform.rotation;
                    Debug.Log("[CommManager] NPC mode — automated rewards active.");
                }
                else
                {
                    Debug.LogError("[CommManager] No IHumanAgent found in scene!");
                }
            }

            SubscribeToHumanEvents();
        }

        // Event wiring
        private void SubscribeToPepperEvents()
        {
            if (pepperController == null) return;
            pepperController.onActionPerformed.AddListener(OnPepperActionPerformed);
            pepperController.onStateChanged.AddListener(OnPepperStateChanged);
        }

        private void UnsubscribeFromPepperEvents()
        {
            if (pepperController == null) return;
            pepperController.onActionPerformed.RemoveListener(OnPepperActionPerformed);
            pepperController.onStateChanged.RemoveListener(OnPepperStateChanged);
        }

        private void SubscribeToHumanEvents()
        {
            if (humanAgent == null) return;
            humanAgent.OnStateChanged.AddListener(OnHumanStateChanged);
            humanAgent.OnTaskChanged.AddListener(OnHumanTaskChanged);
        }

        private void UnsubscribeFromHumanEvents()
        {
            if (humanAgent == null) return;
            humanAgent.OnStateChanged.RemoveListener(OnHumanStateChanged);
            humanAgent.OnTaskChanged.RemoveListener(OnHumanTaskChanged);
        }

        // Action execution

        /// <summary>Called by PepperAgent every decision step.</summary>
        public void ExecutePepperAction(PepperController.AgentAction action)
        {
            if (pepperController == null) return;

            if (action == PepperController.AgentAction.HandShake && !canHandshake)
            {
                Log("Handshake blocked — on cooldown.");
                return;
            }

            pepperController.ExecuteAction(action);
            EvaluateReward(action);
        }

        // Reward logic

        /// <summary>
        /// Maps (task, action) pairs to rewards.
        /// Only fires in NPC mode — in VR mode the human trainer is the sole reward source.
        /// </summary>
        private void EvaluateReward(PepperController.AgentAction action)
        {
            if (isVRMode || pepperAgent == null || humanAgent == null) return;

            int taskId = CurrentNPCTaskId;
            float distance = CurrentDistance;
            var npcState = humanAgent.CurrentState;

            // Reset the gate when task or NPC state changes
            bool newEvent = taskId != lastRewardedTaskId || npcState != lastRewardedNPCState;
            if (newEvent)
            {
                taskRewardedThisEvent = false;
                lastRewardedTaskId = taskId;
                lastRewardedNPCState = npcState;
            }

            // Only reward the first action per task event (prevents spamming)
            if (taskRewardedThisEvent) return;

            (bool correct, float reward) = ScoreAction(taskId, action, distance);

            pepperAgent.AddReward(reward);
            taskRewardedThisEvent = true;

            Log($"Reward {reward:+0.00;-0.00} | Task {taskId} | Action {action} | Correct: {correct}");
        }

        /// <summary>Returns whether the action was correct and the reward value.</summary>
        private static (bool correct, float reward) ScoreAction(
            int taskId, PepperController.AgentAction action, float distance)
        {
            return taskId switch
            {
                2 => Score(action == PepperController.AgentAction.HandShake, 1.0f, -0.2f), // Handshake task
                7 => Score(action == PepperController.AgentAction.Wave, 1.0f, -0.2f),      // Wave task
                6 => Score(action == PepperController.AgentAction.Talk, 1.0f, -0.2f),      // Talk task
                _ => distance <= 5f
                    ? Score(action == PepperController.AgentAction.Look, 1.0f, -0.1f)          // NPC nearby
                    : Score(action == PepperController.AgentAction.DoNothing, 0.001f, -0.1f)   // NPC far away
            };
        }

        private static (bool, float) Score(bool correct, float goodReward, float badReward)
            => (correct, correct ? goodReward : badReward);

        // Episode reset

        public void ResetSimulation()
        {
            ResetHandshake();
            ResetRewardGate();
            ResetPepper();
            ResetHuman();
            Debug.Log($"Total Tasks Performed: {totalTasksPerformed}");
            totalTasksPerformed = 0;
        }

        private void ResetPepper()
        {
            if (pepperController == null) return;
            pepperController.CurrentState = PepperController.PepperState.Idle;
            pepperController.StopLooking();
            pepperController.transform.SetPositionAndRotation(initialPepperPosition, initialPepperRotation);
        }

        private void ResetHuman()
        {
            if (humanAgent == null) return;

            humanAgent.StopMovement();
            humanAgent.ClearCurrentTask();

            // Restore NPC's world position (VR player moves themselves — skip)
            if (!isVRMode && humanAgent is NPCController npc)
                npc.transform.SetPositionAndRotation(initialNPCPosition, initialNPCRotation);

            humanAgent.ForceStartTask();
        }

        public void ResetRewardGate()
        {
            lastRewardedTaskId = -1;
            lastRewardedNPCState = NPCController.NPCState.Idle;
            taskRewardedThisEvent = false;
        }

        // Handshake logic
        private void OnPepperActionPerformed(PepperController.AgentAction action)
        {
            if (action == PepperController.AgentAction.HandShake
                && canHandshake
                && CurrentDistance <= interactionDistanceThreshold)
            {
                StartHandshake();
            }
        }

        private void OnPepperStateChanged(PepperController.PepperState state)
        {
            if (isHandshakeInProgress && state == PepperController.PepperState.Idle)
                ResetHandshake();
        }

        private void OnHumanStateChanged(NPCController.NPCState state)
        {
            if (isHandshakeInProgress && state == NPCController.NPCState.PerformingTask)
                CompleteHandshake();
        }

        private void OnHumanTaskChanged(NPCTask task)
        {
            taskRewardedThisEvent = false;
            lastRewardedTaskId = task?.id ?? -1;
            lastRewardedNPCState = humanAgent?.CurrentState ?? NPCController.NPCState.Idle;
            Log($"New task started: {task?.taskName ?? "none"} (id={lastRewardedTaskId})");
            totalTasksPerformed++;
        }

        private void StartHandshake()
        {
            isHandshakeInProgress = true;
            canHandshake = false;
            StartCoroutine(HandshakeCooldownCoroutine());
        }

        private void CompleteHandshake()
        {
            ResetHandshake();
            pepperAgent?.EndEpisodeWithReason("Handshake success");
        }

        public void ResetHandshake()
        {
            isHandshakeInProgress = false;
            canHandshake = true;
        }

        private System.Collections.IEnumerator HandshakeCooldownCoroutine()
        {
            yield return new WaitForSeconds(handshakeCooldown);
            canHandshake = true;
        }

        // Debug keyboard (non-VR only)
        private void HandleDebugKeys()
        {
            if (Input.GetKeyDown(KeyCode.I)) ExecutePepperAction(PepperController.AgentAction.Talk);
            if (Input.GetKeyDown(KeyCode.W)) ExecutePepperAction(PepperController.AgentAction.DoNothing);
            if (Input.GetKeyDown(KeyCode.H)) ExecutePepperAction(PepperController.AgentAction.Look);
            if (Input.GetKeyDown(KeyCode.L)) ExecutePepperAction(PepperController.AgentAction.Wave);
            if (Input.GetKeyDown(KeyCode.R)) ExecutePepperAction(PepperController.AgentAction.HandShake);

            if (Input.GetKeyDown(KeyCode.UpArrow))
            {
                pepperAgent?.AddReward(keyboardRewardAmount);
                currentFeedback = keyboardRewardAmount;
                Log($"Manual reward: +{keyboardRewardAmount}");
            }

            if (Input.GetKeyDown(KeyCode.DownArrow))
            {
                pepperAgent?.AddReward(-keyboardRewardAmount);
                currentFeedback = -keyboardRewardAmount;
                Log($"Manual reward: -{keyboardRewardAmount}");
            }
        }

        // Helpers
        private float DistanceBetweenAgents()
        {
            if (pepperController == null || humanAgent?.Transform == null)
                return float.MaxValue;

            return Vector3.Distance(
                pepperController.transform.position,
                humanAgent.Transform.position);
        }

        private void Log(string msg)
        {
            if (logInteractions)
                Debug.Log($"[CommManager] {msg}");
        }
    }
}