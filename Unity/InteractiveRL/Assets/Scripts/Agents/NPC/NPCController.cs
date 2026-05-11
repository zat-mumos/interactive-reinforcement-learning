using System.Collections;
using System.Collections.Generic;
using Agents;
using Tasks;
using UnityEngine;
using UnityEngine.AI;
using UnityEngine.Events;

namespace Agents.NPC
{
    public class NPCController : MonoBehaviour, IHumanAgent
    {
        [Header("Tasks")] public List<NPCTask> allTasks = new();

        [Header("Settings")]
        [Tooltip("Seconds to wait before picking the next task. Use 1 for training, 3-5 for demo.")]
        public float timeBetweenTasks = 1f;

        [Header("References")] [SerializeField]
        private NPCAnimationController animationController;

        [Header("State Events")] [SerializeField]
        private UnityEvent<NPCState> onStateChanged = new();

        [SerializeField] private UnityEvent<NPCTask> onTaskChanged = new();

        public UnityEvent<NPCState> OnStateChanged => onStateChanged;
        public UnityEvent<NPCTask> OnTaskChanged => onTaskChanged;

        public NPCTask CurrentTask => currentTask;
        public Transform Transform => transform;

        private NavMeshAgent navAgent;
        private NPCTask currentTask;
        private Transform currentTarget;

        private float waitTimer;
        private float taskTimer;
        private float searchTimer;

        private bool hasStartedTask;
        private bool hasReachedTarget;

        public enum NPCState
        {
            Idle,
            WaitingBetweenTasks,
            Transitioning,
            SearchingForTarget,
            MovingToTask,
            PerformingTask
        }

        private NPCState _currentState = NPCState.Idle;

        public NPCState CurrentState
        {
            get => _currentState;
            private set
            {
                if (_currentState == value) return;
                _currentState = value;

                // Reset per-state timers / flags
                switch (_currentState)
                {
                    case NPCState.WaitingBetweenTasks:
                        waitTimer = 0f;
                        break;
                    case NPCState.MovingToTask:
                        hasReachedTarget = false;
                        break;
                    case NPCState.PerformingTask:
                        taskTimer = 0f;
                        hasStartedTask = false;
                        break;
                    case NPCState.SearchingForTarget:
                        searchTimer = 0f;
                        break;
                }

                onStateChanged?.Invoke(_currentState);
            }
        }

        // IHumanAgent requires the property without a setter - expose via explicit impl.
        NPCState IHumanAgent.CurrentState => CurrentState;

        private void Start()
        {
            navAgent = GetComponent<NavMeshAgent>();
            if (animationController == null)
                animationController = GetComponent<NPCAnimationController>();

            CurrentState = NPCState.WaitingBetweenTasks;
        }

        private void Update()
        {
            switch (CurrentState)
            {
                case NPCState.WaitingBetweenTasks:
                    UpdateWaiting();
                    break;
                case NPCState.Transitioning:
                    UpdateTransition();
                    break;
                case NPCState.SearchingForTarget:
                    UpdateSearching();
                    break;
                case NPCState.MovingToTask:
                    UpdateMoving();
                    break;
                case NPCState.PerformingTask:
                    UpdatePerforming();
                    break;
                case NPCState.Idle:
                    UpdateIdle();
                    break;
            }
        }

        private void UpdateIdle()
        {
            if (allTasks.Count > 0)
                CurrentState = NPCState.WaitingBetweenTasks;
        }

        private void UpdateWaiting()
        {
            waitTimer += Time.deltaTime;
            if (waitTimer >= timeBetweenTasks)
                PickRandomTask();
        }

        private void UpdateTransition()
        {
            CurrentState = currentTask != null
                ? NPCState.SearchingForTarget
                : NPCState.WaitingBetweenTasks;
        }

        private void UpdateSearching()
        {
            if (currentTask == null)
            {
                CurrentState = NPCState.WaitingBetweenTasks;
                return;
            }

            // No target object needed - go straight to performing
            if (string.IsNullOrEmpty(currentTask.targetObjectName))
            {
                CurrentState = NPCState.PerformingTask;
                return;
            }

            var targetObj = GameObject.Find(currentTask.targetObjectName);
            if (targetObj != null)
            {
                currentTarget = targetObj.transform;
                CurrentState = NPCState.MovingToTask;
                return;
            }

            // Time-out if target is never found
            searchTimer += Time.deltaTime;
            if (searchTimer > 5f)
            {
                Debug.LogWarning(
                    $"[NPC] Target '{currentTask.targetObjectName}' not found for task '{currentTask.taskName}' - skipping.");
                ClearCurrentTask();
            }
        }

        private void UpdateMoving()
        {
            if (currentTarget == null)
            {
                CurrentState = NPCState.SearchingForTarget;
                return;
            }

            // navAgent.SetDestination(currentTarget.position);
            if (NavMesh.SamplePosition(currentTarget.position, out NavMeshHit hit, 2f, NavMesh.AllAreas))
                navAgent.SetDestination(hit.position);
            else
                Debug.LogWarning("[NPC] No valid NavMesh position found, skipping navigation.");

            animationController?.PlayWalk();

            float dist = Vector3.Distance(transform.position, currentTarget.position);
            if (!hasReachedTarget && dist <= currentTask.acceptanceRadius)
            {
                animationController?.PlayIdle();
                StartCoroutine(RotateThenPerform());
            }
        }

        private IEnumerator RotateThenPerform()
        {
            if (animationController != null && currentTarget != null)
                yield return animationController.RotateToTargetCoroutine(currentTarget, 0.5f);

            hasReachedTarget = true;
            CurrentState = NPCState.PerformingTask;
        }

        private void UpdatePerforming()
        {
            // Fire events and start animation on the first frame of this state.
            if (!hasStartedTask)
            {
                hasStartedTask = true;
                onTaskChanged?.Invoke(currentTask);

                if (currentTask != null && !string.IsNullOrEmpty(currentTask.animationName))
                    animationController?.PlayTaskAnimation(currentTask.animationName);
            }

            taskTimer += Time.deltaTime;

            if (currentTask == null || taskTimer >= currentTask.taskDuration)
            {
                Debug.Log($"[NPC] Task complete: {currentTask?.taskName}");
                ClearCurrentTask();
            }
        }


        private void PickRandomTask()
        {
            if (allTasks.Count == 0)
            {
                CurrentState = NPCState.Idle;
                return;
            }

            currentTask = allTasks[Random.Range(0, allTasks.Count)];
            currentTarget = null;
            hasReachedTarget = false;
            hasStartedTask = false;

            Debug.Log($"[NPC] Picked task: {currentTask.taskName}");
            CurrentState = NPCState.Transitioning;
        }

        //Immediately starts a random task, skipping the wait timer.
        public void ForceStartTask()
        {
            if (allTasks.Count == 0)
            {
                Debug.LogWarning("[NPC] ForceStartTask: no tasks assigned.");
                CurrentState = NPCState.Idle;
                return;
            }

            currentTask = allTasks[Random.Range(0, allTasks.Count)];
            currentTarget = null;
            hasReachedTarget = false;
            hasStartedTask = false;
            waitTimer = 0f;
            taskTimer = 0f;

            Debug.Log($"[NPC] Force-starting task: {currentTask.taskName}");
            CurrentState = NPCState.Transitioning;
        }

        public void ClearCurrentTask()
        {
            hasStartedTask = false;
            currentTask = null;
            currentTarget = null;
            taskTimer = 0f;
            CurrentState = NPCState.WaitingBetweenTasks;
        }

        public void StopMovement()
        {
            if (navAgent == null) return;
            navAgent.ResetPath();
            navAgent.velocity = Vector3.zero;
        }
    }
}