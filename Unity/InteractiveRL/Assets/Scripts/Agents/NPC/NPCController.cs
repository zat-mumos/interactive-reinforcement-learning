using System.Collections;
using System.Collections.Generic;
using Tasks;
using UnityEngine;
using UnityEngine.AI;
using UnityEngine.Events;

namespace Agents.NPC
{
    public class NPCController : MonoBehaviour
    {
        [Header("Tasks")] public List<NPCTask> allTasks = new List<NPCTask>();

        [Header("Settings")] [Tooltip("Seconds to wait between tasks. Use 1f for training, 3-5f for deployment.")]
        public float timeBetweenTasks = 1f;

        [Header("State Events")] public UnityEvent<NPCState> onStateChanged;
        public UnityEvent<NPCTask> onTaskChanged;

        // Components
        private NavMeshAgent agent;
        [SerializeField] private NPCAnimationController animationController;
        private NPCTask currentTask;
        private Transform currentTarget;

        // Timing variables
        private float waitTimer;
        private float taskTimer;
        private bool hasStartedTask = false;
        private bool hasReachedTarget = false;

        public enum NPCState
        {
            Idle,
            WaitingBetweenTasks,
            MovingToTask,
            PerformingTask,
            SearchingForTarget,
            Transitioning
        }

        private NPCState currentState = NPCState.Idle;

        public NPCState CurrentState
        {
            get { return currentState; }
            set
            {
                if (currentState != value)
                {
                    currentState = value;

                    if (currentState == NPCState.MovingToTask)
                        hasReachedTarget = false;
                    else if (currentState == NPCState.PerformingTask)
                        taskTimer = 0f;
                    else if (currentState == NPCState.WaitingBetweenTasks)
                        waitTimer = 0f;
                    else if (currentState == NPCState.Transitioning)
                        hasStartedTask = false;

                    onStateChanged?.Invoke(currentState);
                }
            }
        }

        public NPCTask CurrentTask => currentTask;

        void Start()
        {
            agent = GetComponent<NavMeshAgent>();
            if (!animationController)
                animationController = GetComponent<NPCAnimationController>();

            if (onStateChanged == null) onStateChanged = new UnityEvent<NPCState>();
            if (onTaskChanged == null) onTaskChanged = new UnityEvent<NPCTask>();

            CurrentState = NPCState.WaitingBetweenTasks;
            waitTimer = 0f;
        }

        void Update()
        {
            switch (CurrentState)
            {
                case NPCState.WaitingBetweenTasks:
                    UpdateWaitingState();
                    break;
                case NPCState.MovingToTask:
                    UpdateMovingState();
                    break;
                case NPCState.PerformingTask:
                    UpdatePerformingState();
                    break;
                case NPCState.SearchingForTarget:
                    UpdateSearchingState();
                    break;
                case NPCState.Idle:
                    UpdateIdleState();
                    break;
                case NPCState.Transitioning:
                    UpdateTransitioningState();
                    break;
            }
        }

        void UpdateWaitingState()
        {
            waitTimer += Time.deltaTime;
            if (waitTimer >= timeBetweenTasks)
                PickRandomTask();
        }

        void UpdateMovingState()
        {
            if (currentTarget == null)
            {
                CurrentState = NPCState.SearchingForTarget;
                return;
            }
            
            agent.SetDestination(currentTarget.position);
            animationController?.PlayWalk();

            float distance = Vector3.Distance(transform.position, currentTarget.position);
            if (distance <= currentTask.acceptanceRadius && !hasReachedTarget)
            {
                animationController?.PlayIdle();
               
                StartCoroutine(RotateToTargetAndContinue());
            }
        }
        
        IEnumerator RotateToTargetAndContinue()
        {
            if (animationController != null && currentTarget != null)
                yield return animationController.RotateToTargetCoroutine(currentTarget, 0.5f);

            hasReachedTarget = true;
            CurrentState = NPCState.PerformingTask;
        }

        void UpdatePerformingState()
        {
            // CommunicationManager sees the correct NPC state when it resets the gate.
            if (!hasStartedTask)
            {
                hasStartedTask = true;
                taskTimer = 0f;

                onTaskChanged?.Invoke(currentTask);

                if (animationController != null && currentTask != null &&
                    !string.IsNullOrEmpty(currentTask.animationName))
                    animationController.PlayTaskAnimation(currentTask.animationName);
                else if (currentTask != null)
                    Debug.Log($"No animation specified for task: {currentTask.taskName}");
            }

            taskTimer += Time.deltaTime;

            if (currentTask && taskTimer >= currentTask.taskDuration)
            {
                Debug.Log($"Task completed: {currentTask.taskName}");
                ClearCurrentTask();
            }
            else if (!currentTask)
            {
                Debug.Log("No task available");
                ClearCurrentTask();
            }
        }

        void UpdateSearchingState()
        {
            if (currentTask == null)
            {
                CurrentState = NPCState.WaitingBetweenTasks;
                return;
            }

            if (string.IsNullOrEmpty(currentTask.targetObjectName))
            {
                CurrentState = NPCState.PerformingTask;
                return;
            }

            GameObject targetObj = GameObject.Find(currentTask.targetObjectName);
            if (targetObj != null)
            {
                currentTarget = targetObj.transform;
                CurrentState = NPCState.MovingToTask;
            }
            else
            {
                taskTimer += Time.deltaTime;
                if (taskTimer > 5f)
                {
                    Debug.LogWarning(
                        $"Target '{currentTask.targetObjectName}' not found for task '{currentTask.taskName}'");
                    currentTask = null;
                    currentTarget = null;
                    CurrentState = NPCState.WaitingBetweenTasks;
                }
            }
        }

        void UpdateIdleState()
        {
            if (allTasks.Count > 0)
                CurrentState = NPCState.WaitingBetweenTasks;
        }

        void UpdateTransitioningState()
        {
            if (currentTask != null)
                CurrentState = NPCState.SearchingForTarget;
            else
                CurrentState = NPCState.WaitingBetweenTasks;
        }


        void PickRandomTask()
        {
            if (allTasks.Count == 0)
            {
                CurrentState = NPCState.Idle;
                return;
            }

            int randomIndex = Random.Range(0, allTasks.Count);
            currentTask = allTasks[randomIndex];
            currentTarget = null;
            hasReachedTarget = false;
            hasStartedTask = false;

            Debug.Log($"NPC picked task: {currentTask.taskName}");
            CurrentState = NPCState.Transitioning;
        }


        /// Skips the wait timer and immediately starts a random task.
        /// so every episode begins with an active task rather than a wait period.
        public void ForceStartTask()
        {
            if (allTasks.Count == 0)
            {
                Debug.LogWarning("[NPCController] ForceStartTask: no tasks assigned.");
                CurrentState = NPCState.Idle;
                return;
            }

            int randomIndex = Random.Range(0, allTasks.Count);
            currentTask = allTasks[randomIndex];
            currentTarget = null;
            hasReachedTarget = false;
            hasStartedTask = false;
            waitTimer = 0f;
            taskTimer = 0f;

            Debug.Log($"[Training] Force-starting task: {currentTask.taskName}");

            // Skip WaitingBetweenTasks — go straight to target search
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

        public void StopNavMeshAgent()
        {
            if (agent != null)
            {
                agent.ResetPath();
                agent.velocity = Vector3.zero;
            }
        }
    }
}