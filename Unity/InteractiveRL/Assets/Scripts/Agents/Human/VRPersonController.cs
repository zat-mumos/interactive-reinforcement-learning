using System.Collections.Generic;
using Agents;
using Agents.NPC;
using Tasks;
using TMPro;
using UnityEngine;
using UnityEngine.Events;

namespace Agents.Human
{

    public class VRPersonController : MonoBehaviour, IHumanAgent
    {
        // ── Inspector ─────────────────────────────────────────────────────────
        [Header("Available Tasks")]
        [Tooltip("Tasks the VR player can perform. Auto-collected from TaskSpots if left empty.")]
        public List<NPCTask> availableTasks = new();

        [Header("Key Bindings")] public KeyCode cycleTaskKey = KeyCode.Tab;
        public KeyCode performTaskKey = KeyCode.Space;
        public KeyCode rewardPlusKey = KeyCode.UpArrow;
        public KeyCode rewardMinusKey = KeyCode.DownArrow;

        [Header("Reward Settings")] public float rewardAmount = 1f;

        [Header("References")] [SerializeField]
        private Transform vrPlayerTransform;

        [SerializeField] private TextMeshProUGUI taskPromptText;

        [Header("State Events")] [SerializeField]
        private UnityEvent<NPCController.NPCState> onStateChanged = new();

        [SerializeField] private UnityEvent<NPCTask> onTaskChanged = new();

        public UnityEvent<NPCController.NPCState> OnStateChanged => onStateChanged;
        public UnityEvent<NPCTask> OnTaskChanged => onTaskChanged;

        public NPCTask CurrentTask => currentTask;
        public Transform Transform => vrPlayerTransform != null ? vrPlayerTransform : transform;
        public NPCController.NPCState CurrentState => currentState;

        private NPCTask currentTask;
        private int selectedTaskIndex;
        private float taskTimer;
        private bool hasStartedTask;

        private NPCController.NPCState currentState = NPCController.NPCState.Idle;

        // Set by CommunicationManager after it finds us, so we can give rewards.
        private Agents.Robot.PepperAgent pepperAgent;

        private void Start()
        {
            // Auto-find XR Origin if transform not assigned
            if (vrPlayerTransform == null)
            {
                var xrOrigin = FindFirstObjectByType<Unity.XR.CoreUtils.XROrigin>();
                vrPlayerTransform = xrOrigin != null ? xrOrigin.transform : transform;

                if (xrOrigin == null)
                    Debug.LogWarning("[VRPerson] XROrigin not found — using own transform as player position.");
            }

            // Auto-collect tasks from TaskSpots in the scene
            if (availableTasks.Count == 0)
            {
                foreach (var spot in FindObjectsByType<TaskSpot>(FindObjectsSortMode.None))
                    if (spot?.task != null && !availableTasks.Contains(spot.task))
                        availableTasks.Add(spot.task);

                Debug.Log($"[VRPerson] Auto-collected {availableTasks.Count} task(s) from TaskSpots.");
            }

            SetState(NPCController.NPCState.WaitingBetweenTasks);
            UpdateUI();
        }

        private void Update()
        {
            HandleRewardKeys();

            switch (currentState)
            {
                case NPCController.NPCState.WaitingBetweenTasks:
                    UpdateWaiting();
                    break;
                case NPCController.NPCState.PerformingTask:
                    UpdatePerforming();
                    break;
            }
        }

        private void UpdateWaiting()
        {
            if (availableTasks.Count == 0) return;

            if (Input.GetKeyDown(cycleTaskKey))
            {
                selectedTaskIndex = (selectedTaskIndex + 1) % availableTasks.Count;
                UpdateUI();
                Debug.Log($"[VRPerson] Selected: {availableTasks[selectedTaskIndex].taskName}");
            }

            if (Input.GetKeyDown(performTaskKey))
                StartTask(availableTasks[selectedTaskIndex]);
        }

        private void UpdatePerforming()
        {
            // Fire task-started events on the first frame
            if (!hasStartedTask)
            {
                hasStartedTask = true;
                taskTimer = 0f;
                onTaskChanged?.Invoke(currentTask);
                Debug.Log($"[VRPerson] Started task: {currentTask.taskName}");
                UpdateUI();
            }

            taskTimer += Time.deltaTime;
            if (taskTimer >= currentTask.taskDuration)
                FinishTask();
        }

        private void HandleRewardKeys()
        {
            if (pepperAgent == null) return;

            if (Input.GetKeyDown(rewardPlusKey))
            {
                pepperAgent.AddReward(rewardAmount);
                Debug.Log($"[VRPerson] Manual reward: +{rewardAmount}");
            }
            else if (Input.GetKeyDown(rewardMinusKey))
            {
                pepperAgent.AddReward(-rewardAmount);
                Debug.Log($"[VRPerson] Manual reward: -{rewardAmount}");
            }
        }

        private void StartTask(NPCTask task)
        {
            currentTask = task;
            hasStartedTask = false;
            taskTimer = 0f;
            SetState(NPCController.NPCState.PerformingTask);
        }

        private void FinishTask()
        {
            Debug.Log($"[VRPerson] Finished task: {currentTask?.taskName}");
            currentTask = null;
            hasStartedTask = false;
            taskTimer = 0f;
            SetState(NPCController.NPCState.WaitingBetweenTasks);
            UpdateUI();
        }

        private void SetState(NPCController.NPCState newState)
        {
            if (currentState == newState) return;
            currentState = newState;
            onStateChanged?.Invoke(currentState);
        }

        public void ForceStartTask()
        {
            currentTask = null;
            hasStartedTask = false;
            taskTimer = 0f;
            selectedTaskIndex = 0;
            SetState(NPCController.NPCState.WaitingBetweenTasks);
            UpdateUI();
            Debug.Log("[VRPerson] Episode reset — Tab to cycle tasks, Space to start.");
        }

        public void ClearCurrentTask() => FinishTask();

        public void StopMovement()
        {
            /* VR player moves themselves */
        }

        // ── Public helpers ────────────────────────────────────────────────────

        /// <summary>Called by CommunicationManager so we can issue rewards directly.</summary>
        public void SetPepperAgent(Agents.Robot.PepperAgent agent) => pepperAgent = agent;

        
        private void UpdateUI()
        {
            if (taskPromptText == null) return;

            if (currentState == NPCController.NPCState.PerformingTask)
            {
                taskPromptText.text = $"Performing: {currentTask?.taskName}…";
                return;
            }

            if (availableTasks.Count == 0)
            {
                taskPromptText.text = "No tasks available";
                return;
            }

            var selected = availableTasks[selectedTaskIndex];
            taskPromptText.text =
                $"[{cycleTaskKey}] Cycle   [{performTaskKey}] Start\n" +
                $"Task: {selected.taskName}  ({selectedTaskIndex + 1}/{availableTasks.Count})";
        }
    }
}