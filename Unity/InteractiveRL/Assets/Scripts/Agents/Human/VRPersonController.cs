using System.Collections.Generic;
using Agents.NPC;
using Tasks;
using TMPro;
using UnityEngine;
using UnityEngine.Events;

namespace Agents.Human
{
    public class VRPersonController : MonoBehaviour
    {
        [Header("Task Spots")] [Tooltip("Leave empty to auto-find all TaskSpots in the scene.")]
        public List<TaskSpot> taskSpots = new List<TaskSpot>();

        [Header("Settings")] [Tooltip("Key the player presses to perform the task at a nearby spot.")]
        public KeyCode performTaskKey = KeyCode.Space;

        [Header("State Events")] public UnityEvent<NPCController.NPCState> onStateChanged;
        public UnityEvent<NPCTask> onTaskChanged;


        [Header("VR References")] [Tooltip("Assign the XR Origin / Camera Offset transform here.")] [SerializeField]
        private Transform vrPlayerTransform;

        [Tooltip("UI Text to show the player's current status.")] [SerializeField]
        private TextMeshProUGUI taskPromptText;

        private NPCTask currentTask;
        private TaskSpot currentSpot;
        private TaskSpot nearestSpot;

        private float taskTimer;
        private bool hasStartedTask;

        private NPCController.NPCState currentState = NPCController.NPCState.Idle;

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

            // Auto-find all TaskSpots in the scene if the list is empty
            if (taskSpots.Count == 0)
            {
                taskSpots = new List<TaskSpot>(FindObjectsByType<TaskSpot>(FindObjectsSortMode.None));
                Debug.Log($"[VRPerson] Auto-found {taskSpots.Count} TaskSpot(s) in scene.");
            }

            if (onStateChanged == null) onStateChanged = new UnityEvent<NPCController.NPCState>();
            if (onTaskChanged == null) onTaskChanged = new UnityEvent<NPCTask>();

            CurrentState = NPCController.NPCState.WaitingBetweenTasks;
        }

        void Update()
        {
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

        void UpdateWaiting()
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

            // Refresh UI only when the active spot changes
            if (nearestSpot != insideSpot)
            {
                nearestSpot = insideSpot;
                UpdatePromptUI();
            }

            // Player presses the key while inside a spot -> start that task
            if (nearestSpot != null && Input.GetKeyDown(performTaskKey))
                BeginTask(nearestSpot);
        }

        void UpdatePerforming()
        {
            // Fire onTaskChanged once at the very start of the task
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

        void BeginTask(TaskSpot spot)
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

        public void ForceStartTask()
        {
            currentTask = null;
            currentSpot = null;
            nearestSpot = null;
            hasStartedTask = false;
            taskTimer = 0f;

            Debug.Log("[VRPerson] Episode reset — walk to a spot and press Space.");
            CurrentState = NPCController.NPCState.WaitingBetweenTasks;
        }

        public void ClearCurrentTask() => FinishTask();

        public void StopNavMeshAgent()
        {
        }

        // ── UI ────────────────────────────────────────────────────────────────

        void UpdatePromptUI()
        {
            if (taskPromptText == null) return;

            switch (currentState)
            {
                case NPCController.NPCState.WaitingBetweenTasks:
                    taskPromptText.text = nearestSpot != null
                        ? $"Press [{performTaskKey}] to perform: {nearestSpot.task.taskName}"
                        : "Walk to a task spot";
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