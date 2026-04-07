using System.Collections.Generic;
using Agents.NPC;
using Managers;
using Tasks;
using TMPro;
using UnityEngine;
using UnityEngine.Events;

namespace Agents.Human
{
    public class VRPersonController : MonoBehaviour
    {
        // ── Free-Task Mode ────────────────────────────────────────────────────
        [Header("Free Task Mode")]
        [Tooltip("All NPCTasks the VR player can perform freely, anywhere. " +
                 "Leave empty to auto-collect one task from every TaskSpot in the scene.")]
        public List<NPCTask> availableTasks = new List<NPCTask>();

        [Tooltip("Cycle through available tasks.")]
        public KeyCode cycleTaskKey = KeyCode.Tab;

        // ── Legacy Spot Mode (kept for non-VR scenes) ─────────────────────────
        [Header("Task Spots (non-VR / legacy)")]
        [Tooltip("Leave empty to auto-find all TaskSpots in the scene.")]
        public List<TaskSpot> taskSpots = new List<TaskSpot>();

        // ── Shared Settings ───────────────────────────────────────────────────
        [Header("Settings")]
        [Tooltip("Key the player presses to start the selected/nearby task.")]
        public KeyCode performTaskKey = KeyCode.Space;

        // ── VR Reward Keys ────────────────────────────────────────────────────
        [Header("VR Training – Reward Keys")]
        [Tooltip("Give the agent a positive reward.")]
        public KeyCode rewardPlusKey = KeyCode.UpArrow;

        [Tooltip("Give the agent a negative reward (punishment).")]
        public KeyCode rewardMinusKey = KeyCode.DownArrow;

        [Tooltip("How much reward is added/subtracted per key press.")]
        public float rewardAmount = 1.0f;

        // ── State Events ──────────────────────────────────────────────────────
        [Header("State Events")]
        public UnityEvent<NPCController.NPCState> onStateChanged;
        public UnityEvent<NPCTask> onTaskChanged;

        // ── VR References ─────────────────────────────────────────────────────
        [Header("VR References")]
        [Tooltip("Assign the XR Origin / Camera Offset transform here.")]
        [SerializeField] private Transform vrPlayerTransform;

        [Tooltip("UI Text to show the player's current status.")]
        [SerializeField] private TextMeshProUGUI taskPromptText;

        // ── Runtime State ─────────────────────────────────────────────────────
        private NPCTask currentTask;
        private TaskSpot currentSpot;   // used only in legacy spot mode
        private TaskSpot nearestSpot;   // used only in legacy spot mode

        private int selectedTaskIndex = 0;

        private float taskTimer;
        private bool hasStartedTask;

        private NPCController.NPCState currentState = NPCController.NPCState.Idle;

        // Filled at Start if we are in VR mode
        private CommunicationManager communicationManager;
        private bool isVRMode = false;

        // ── Public API ────────────────────────────────────────────────────────
        public NPCTask CurrentTask => currentTask;
        public Transform Transform => vrPlayerTransform != null ? vrPlayerTransform : transform;
        public void CompleteCurrentTask() => FinishTask();

        public NPCController.NPCState CurrentState
        {
            get => currentState;
            set
            {
                if (currentState == value) return;
                currentState = value;

                if (currentState == NPCController.NPCState.PerformingTask)
                    taskTimer = 0f;

                onStateChanged?.Invoke(currentState);
                UpdatePromptUI();
            }
        }

        // ─────────────────────────────────────────────────────────────────────
        void Start()
        {
            // Auto-find XR Origin if not assigned
            if (vrPlayerTransform == null)
            {
                var xrOrigin = FindFirstObjectByType<Unity.XR.CoreUtils.XROrigin>();
                if (xrOrigin != null)
                    vrPlayerTransform = xrOrigin.transform;
                else
                    Debug.LogWarning("[VRPersonController] vrPlayerTransform not assigned — using this transform.");
            }

            // Detect VR mode: this component being present means we ARE in the VR scene.
            // CommunicationManager will also pick this up to disable automated rewards.
            communicationManager = FindFirstObjectByType<CommunicationManager>();
            isVRMode = true; // this script only runs when we are in the VR scene

            // Build the free-task list from TaskSpots if not manually assigned
            if (availableTasks.Count == 0)
            {
                var spots = FindObjectsByType<TaskSpot>(FindObjectsSortMode.None);
                foreach (var s in spots)
                    if (s != null && s.task != null && !availableTasks.Contains(s.task))
                        availableTasks.Add(s.task);

                Debug.Log($"[VRPerson] Auto-collected {availableTasks.Count} task(s) from TaskSpots.");
            }

            // Also populate legacy spot list (still used if availableTasks is somehow empty)
            if (taskSpots.Count == 0)
            {
                taskSpots = new List<TaskSpot>(FindObjectsByType<TaskSpot>(FindObjectsSortMode.None));
            }

            if (onStateChanged == null) onStateChanged = new UnityEvent<NPCController.NPCState>();
            if (onTaskChanged == null) onTaskChanged = new UnityEvent<NPCTask>();

            selectedTaskIndex = 0;
            CurrentState = NPCController.NPCState.WaitingBetweenTasks;
        }

        // ─────────────────────────────────────────────────────────────────────
        void Update()
        {
            HandleRewardKeys();

            switch (currentState)
            {
                case NPCController.NPCState.WaitingBetweenTasks:
                    if (isVRMode)
                        UpdateWaitingFree();
                    else
                        UpdateWaitingSpot();
                    break;

                case NPCController.NPCState.PerformingTask:
                    UpdatePerforming();
                    break;
            }
        }

        // ── VR free-task waiting ──────────────────────────────────────────────
        void UpdateWaitingFree()
        {
            if (availableTasks.Count == 0) return;

            // Cycle through the task list
            if (Input.GetKeyDown(cycleTaskKey))
            {
                selectedTaskIndex = (selectedTaskIndex + 1) % availableTasks.Count;
                UpdatePromptUI();
                Debug.Log($"[VRPerson] Selected task: {availableTasks[selectedTaskIndex].taskName}");
            }

            // Start the selected task anywhere, no spot required
            if (Input.GetKeyDown(performTaskKey))
                BeginFreeTask(availableTasks[selectedTaskIndex]);
        }

        // ── Legacy spot-based waiting (unchanged) ─────────────────────────────
        void UpdateWaitingSpot()
        {
            TaskSpot insideSpot = null;
            foreach (var spot in taskSpots)
            {
                if (spot != null && spot.PlayerInRange)
                {
                    insideSpot = spot;
                    break;
                }
            }

            if (nearestSpot != insideSpot)
            {
                nearestSpot = insideSpot;
                UpdatePromptUI();
            }

            if (nearestSpot != null && Input.GetKeyDown(performTaskKey))
                BeginSpotTask(nearestSpot);
        }

        // ── Performing (shared) ───────────────────────────────────────────────
        void UpdatePerforming()
        {
            if (!hasStartedTask)
            {
                hasStartedTask = true;
                taskTimer = 0f;
                onTaskChanged?.Invoke(currentTask);
                Debug.Log($"[VRPerson] Started task: {currentTask.taskName}");
            }

            taskTimer += Time.deltaTime;

            if (taskTimer >= currentTask.taskDuration)
            {
                Debug.Log($"[VRPerson] Completed task: {currentTask.taskName}");
                FinishTask();
            }
        }

        // ── Reward keys ───────────────────────────────────────────────────────
        void HandleRewardKeys()
        {
            if (!isVRMode || communicationManager == null) return;

            var agent = communicationManager.PepperAgent;
            if (agent == null) return;

            if (Input.GetKeyDown(rewardPlusKey))
            {
                agent.AddReward(rewardAmount);
                Debug.Log($"[VRPerson] Manual reward: +{rewardAmount}");
            }
            else if (Input.GetKeyDown(rewardMinusKey))
            {
                agent.AddReward(-rewardAmount);
                Debug.Log($"[VRPerson] Manual reward: -{rewardAmount}");
            }
        }

        // ── Task lifecycle ────────────────────────────────────────────────────
        void BeginFreeTask(NPCTask task)
        {
            currentSpot = null;
            currentTask = task;
            hasStartedTask = false;
            taskTimer = 0f;
            CurrentState = NPCController.NPCState.PerformingTask;
        }

        void BeginSpotTask(TaskSpot spot)
        {
            currentSpot = spot;
            currentTask = spot.task;
            hasStartedTask = false;
            taskTimer = 0f;
            CurrentState = NPCController.NPCState.PerformingTask;
        }

        void FinishTask()
        {
            currentTask = null;
            currentSpot = null;
            hasStartedTask = false;
            taskTimer = 0f;
            CurrentState = NPCController.NPCState.WaitingBetweenTasks;
        }

        // ── Public reset helpers (called by CommunicationManager) ─────────────
        public void ForceStartTask()
        {
            currentTask = null;
            currentSpot = null;
            nearestSpot = null;
            hasStartedTask = false;
            taskTimer = 0f;
            selectedTaskIndex = 0;

            Debug.Log(isVRMode
                ? "[VRPerson] Episode reset — press Tab to cycle tasks, Space to start."
                : "[VRPerson] Episode reset — walk to a spot and press Space.");

            CurrentState = NPCController.NPCState.WaitingBetweenTasks;
        }

        public void ClearCurrentTask() => FinishTask();

        public void StopNavMeshAgent() { }

        // ── UI ────────────────────────────────────────────────────────────────
        void UpdatePromptUI()
        {
            if (taskPromptText == null) return;

            switch (currentState)
            {
                case NPCController.NPCState.WaitingBetweenTasks:
                    if (isVRMode)
                    {
                        if (availableTasks.Count > 0)
                        {
                            var sel = availableTasks[selectedTaskIndex];
                            taskPromptText.text =
                                $"[{cycleTaskKey}] Cycle  [{performTaskKey}] Start\n" +
                                $"Selected: {sel.taskName}  ({selectedTaskIndex + 1}/{availableTasks.Count})";
                        }
                        else
                        {
                            taskPromptText.text = "No tasks available";
                        }
                    }
                    else
                    {
                        taskPromptText.text = nearestSpot != null
                            ? $"Press [{performTaskKey}] to perform: {nearestSpot.task.taskName}"
                            : "Walk to a task spot";
                    }
                    break;

                case NPCController.NPCState.PerformingTask:
                    taskPromptText.text = $"Performing: {currentTask?.taskName}…";
                    break;

                default:
                    taskPromptText.text = "";
                    break;
            }
        }
    }
}