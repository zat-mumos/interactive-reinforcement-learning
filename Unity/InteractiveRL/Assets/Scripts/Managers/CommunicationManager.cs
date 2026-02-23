using System.Collections;
using Agents.NPC;
using Agents.Robot;
using Tasks;
using UnityEngine;

namespace Managers
{
    public class CommunicationManager : MonoBehaviour
    {
        [Header("Agent References")] [SerializeField]
        private PepperController pepperController;

        [SerializeField] private NPCController npcController;

        [Header("Interaction Settings")] [SerializeField]
        private float interactionDistanceThreshold = 3.0f;

        [SerializeField] private float handshakeCooldown = 3.0f;

        [Header("Keyboard Controls")] [SerializeField]
        private KeyCode keyWait = KeyCode.I;

        [SerializeField] private KeyCode keyDoNothing = KeyCode.W;
        [SerializeField] private KeyCode keyLook = KeyCode.H;
        [SerializeField] private KeyCode keyWave = KeyCode.L;
        [SerializeField] private KeyCode keyHandshake = KeyCode.R;
        [SerializeField] private KeyCode feedbackPlus = KeyCode.UpArrow;
        [SerializeField] private KeyCode feedbackMinus = KeyCode.DownArrow;

        [Header("AI / ML-Agents")] [SerializeField]
        private PepperAgent pepperAgent;

        [SerializeField] private float keyboardFeedbackAmount = 1.0f;
        private float currentFeedback = 0.0f;

        [Header("Debug")] [SerializeField] private bool logInteractions = true;

        private bool isHandshakeInProgress = false;
        private bool canHandshake = true;
        private Coroutine currentHandshakeCoroutine;


        // Reward gating: only reward once per unique task event
        private int lastRewardedTaskId = -1;
        private NPCController.NPCState lastRewardedNPCState = NPCController.NPCState.Idle;
        private bool taskRewardedThisEvent = false;

        public float CurrentFeedback => currentFeedback;

        public PepperController.PepperState CurrentPepperState =>
            pepperController != null ? pepperController.CurrentState : PepperController.PepperState.Idle;

        public NPCController.NPCState CurrentNPCState =>
            npcController != null ? npcController.CurrentState : NPCController.NPCState.Idle;

        public float CurrentDistance => GetDistanceBetweenAgents();

        public bool IsHandshakeInProgress => isHandshakeInProgress;
        public bool CanHandshake => canHandshake;

        public PepperController PepperController => pepperController;
        public NPCController NpcController => npcController;
        public PepperAgent PepperAgent => pepperAgent;

        private Vector3 initialPepperPosition;
        private Quaternion initialPepperRotation;
        private Vector3 initialNPCPosition;
        private Quaternion initialNPCRotation;

        public int CurrentNPCTaskId
        {
            get
            {
                if (npcController == null || npcController.CurrentTask == null)
                    return 0;
                return npcController.CurrentTask.id;
            }
        }

        private void Awake()
        {
            if (pepperController != null)
            {
                initialPepperPosition = pepperController.transform.position;
                initialPepperRotation = pepperController.transform.rotation;
            }

            if (npcController != null)
            {
                initialNPCPosition = npcController.transform.position;
                initialNPCRotation = npcController.transform.rotation;
            }
        }

        private void Start()
        {
            ValidateReferences();
            SubscribeToEvents();

            if (pepperAgent == null)
            {
                pepperAgent = FindFirstObjectByType<PepperAgent>();
                if (pepperAgent != null)
                    pepperAgent.SetCommunicationManager(this);
            }
        }

        private void OnDestroy()
        {
            UnsubscribeFromEvents();
        }

        private void Update()
        {
            HandleKeyboardInput();
        }

        private void ValidateReferences()
        {
            if (pepperController == null)
                pepperController = FindFirstObjectByType<PepperController>();
            if (npcController == null)
                npcController = FindFirstObjectByType<NPCController>();
        }

        private void SubscribeToEvents()
        {
            if (pepperController != null)
            {
                pepperController.onActionPerformed.AddListener(HandlePepperAction);
                pepperController.onStateChanged.AddListener(HandlePepperStateChange);
            }

            if (npcController != null)
            {
                npcController.onStateChanged.AddListener(HandleNPCStateChange);
                npcController.onTaskChanged.AddListener(HandleNPCTaskChange);
            }
        }

        private void UnsubscribeFromEvents()
        {
            if (pepperController != null)
            {
                pepperController.onActionPerformed.RemoveListener(HandlePepperAction);
                pepperController.onStateChanged.RemoveListener(HandlePepperStateChange);
            }

            if (npcController != null)
            {
                npcController.onStateChanged.RemoveListener(HandleNPCStateChange);
                npcController.onTaskChanged.RemoveListener(HandleNPCTaskChange);
            }
        }

        #region Keyboard Input

        private void HandleKeyboardInput()
        {
            if (Input.GetKeyDown(keyWait) || Input.GetKeyDown(KeyCode.Alpha0))
                ExecutePepperAction(PepperController.AgentAction.Talk);
            else if (Input.GetKeyDown(keyDoNothing) || Input.GetKeyDown(KeyCode.Alpha1))
                ExecutePepperAction(PepperController.AgentAction.DoNothing);
            else if (Input.GetKeyDown(keyLook) || Input.GetKeyDown(KeyCode.Alpha2))
                ExecutePepperAction(PepperController.AgentAction.Look);
            else if (Input.GetKeyDown(keyWave) || Input.GetKeyDown(KeyCode.Alpha3))
                ExecutePepperAction(PepperController.AgentAction.Wave);
            else if (Input.GetKeyDown(keyHandshake) || Input.GetKeyDown(KeyCode.Alpha4))
                ExecutePepperAction(PepperController.AgentAction.HandShake);
            else if (Input.GetKeyDown(feedbackPlus) || Input.GetKeyDown(KeyCode.Plus))
            {
                currentFeedback = keyboardFeedbackAmount;
                pepperAgent.AddReward(currentFeedback);
            }
            else if (Input.GetKeyDown(feedbackMinus) || Input.GetKeyDown(KeyCode.Minus))
            {
                currentFeedback = (-1 * keyboardFeedbackAmount);
                pepperAgent.AddReward(currentFeedback);
            }
        }

        #endregion

        #region Action Execution

        public void ExecutePepperAction(PepperController.AgentAction action)
        {
            if (pepperController == null) return;

            if (action == PepperController.AgentAction.HandShake && !canHandshake)
            {
                LogInteraction("Handshake blocked - on cooldown or too far");
                return;
            }

            pepperController.ExecuteAction(action);
            EvaluatePepperActionReward(action);
        }

        #endregion

        #region Reward Logic

        private void EvaluatePepperActionReward(PepperController.AgentAction action)
        {
            if (pepperAgent == null) return;

            int taskId = CurrentNPCTaskId;
            float distance = CurrentDistance;
            var npcState = npcController.CurrentState;

            // Detect new task event (task id or NPC state changed)
            bool isNewEvent = (taskId != lastRewardedTaskId) || (npcState != lastRewardedNPCState);
            if (isNewEvent)
            {
                taskRewardedThisEvent = false;
                lastRewardedTaskId = taskId;
                lastRewardedNPCState = npcState;
            }

            // NPC not performing a task: penalise non-idle actions
            if (npcState != NPCController.NPCState.PerformingTask)
            {
                if (action != PepperController.AgentAction.DoNothing)
                    pepperAgent.AddReward(-0.1f);
                return;
            }

            // Gate: only reward the FIRST action per task event
            if (taskRewardedThisEvent) return;

            bool taskCorrect = false;
            float taskReward = 0f;

            switch (taskId)
            {
                case 2: // Handshake
                    taskCorrect = action == PepperController.AgentAction.HandShake;
                    taskReward = taskCorrect ? 1.0f : -0.2f;
                    break;

                case 7: // WaveFromDistance
                    taskCorrect = action == PepperController.AgentAction.Wave;
                    taskReward = taskCorrect ? 1.0f : -0.2f;
                    break;

                case 6: // TalkInMiddle
                    taskCorrect = action == PepperController.AgentAction.Talk;
                    taskReward = taskCorrect ? 1.0f : -0.2f;
                    break;

                default:
                    if (distance <= 5.0f)
                    {
                        taskCorrect = action == PepperController.AgentAction.Look;
                        taskReward = taskCorrect ? 1.0f : -0.05f;
                    }
                    else
                    {
                        taskCorrect = action == PepperController.AgentAction.DoNothing;
                        taskReward = taskCorrect ? 0.0f : -0.1f;
                    }

                    break;
            }

            pepperAgent.AddReward(taskReward);
            taskRewardedThisEvent = true;

            if (logInteractions)
                Debug.Log($"[Reward {taskReward:F2}] Task {taskId} | Action {action} | Correct: {taskCorrect}");
        }

        #endregion

        #region Event Handlers

        private void HandlePepperAction(PepperController.AgentAction action)
        {
            if (action == PepperController.AgentAction.HandShake &&
                canHandshake && CurrentDistance <= interactionDistanceThreshold)
                StartHandshakeInteraction();
        }

        private void HandlePepperStateChange(PepperController.PepperState state)
        {
            if (state == PepperController.PepperState.Idle && isHandshakeInProgress)
                ResetHandshake();
        }

        private void HandleNPCStateChange(NPCController.NPCState state)
        {
            if (isHandshakeInProgress && state == NPCController.NPCState.PerformingTask)
                CompleteHandshake();
        }

        private void HandleNPCTaskChange(NPCTask task)
        {
            // Fired from NPCController.UpdatePerformingState() — NPC state is
            // guaranteed PerformingTask here. Reset the gate for the new task.
            taskRewardedThisEvent = false;
            lastRewardedTaskId = task != null ? task.id : -1;
            lastRewardedNPCState = npcController != null
                ? npcController.CurrentState
                : NPCController.NPCState.Idle;

            if (logInteractions)
                Debug.Log($"[NPC Task] Started: {(task != null ? task.taskName : "none")} (id={lastRewardedTaskId})");
        }

        #endregion

        #region Handshake Logic

        private void StartHandshakeInteraction()
        {
            isHandshakeInProgress = true;
            canHandshake = false;

            if (currentHandshakeCoroutine != null)
                StopCoroutine(currentHandshakeCoroutine);
            currentHandshakeCoroutine = StartCoroutine(HandshakeCooldown());
        }

        private void CompleteHandshake()
        {
            if (!pepperAgent) return;
            ResetHandshake();
            pepperAgent.EndEpisodeWithReason("Handshake success");
        }

        public void ResetHandshake()
        {
            isHandshakeInProgress = false;
            canHandshake = true;
            LogInteraction("Handshake reset");
        }

        public void ResetSimulation()
        {
            // 1. Handshake state
            ResetHandshake();

            // 2. Reward gate
            ResetRewardGate();

            // 3. Pepper: reset position and animation state
            if (pepperController != null)
            {
                pepperController.CurrentState = PepperController.PepperState.Idle;
                pepperController.StopLooking();
                pepperController.transform.SetPositionAndRotation(
                    initialPepperPosition, initialPepperRotation);
            }

            // 4. NPC: reset position, clear task, immediately start a new task.
            //    ForceStartTask() skips timeBetweenTasks so every episode starts
            //    with an active NPC task — the agent sees task observations from step 1.
            if (npcController != null)
            {
                npcController.StopNavMeshAgent();
                npcController.ClearCurrentTask();
                npcController.transform.SetPositionAndRotation(
                    initialNPCPosition, initialNPCRotation);
                npcController.ForceStartTask();
            }
        }

        public void ResetRewardGate()
        {
            lastRewardedTaskId = -1;
            lastRewardedNPCState = NPCController.NPCState.Idle;
            taskRewardedThisEvent = false;
        }

        private IEnumerator HandshakeCooldown()
        {
            yield return new WaitForSeconds(handshakeCooldown);
            canHandshake = true;
        }

        #endregion

        #region Helpers

        private float GetDistanceBetweenAgents()
        {
            if (pepperController == null || npcController == null)
                return float.MaxValue;
            return Vector3.Distance(
                pepperController.transform.position,
                npcController.transform.position);
        }

        private void LogInteraction(string message)
        {
            if (logInteractions)
                Debug.Log($"[Interaction] {message}");
        }

        #endregion
    }
}