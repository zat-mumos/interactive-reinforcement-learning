using Agents;
using Agents.NPC;
using Agents.Robot;
using UnityEngine;
using UnityEngine.Events;

namespace Managers.Reward
{
    // Experiment 1: Robot gets rewards automatically based on task success

    public class AutonomousRewardProvider : MonoBehaviour, IRewardProvider
    {
        [Header("Reward Values")]
        public float correctReward = 1f;
        public float wrongPenalty = -0.2f;
        
        [Header("Distance Settings")]
        public float interactionDistance = 5f;
        
        public bool IsEnabled { get; set; } = true;
        public UnityEvent<float> OnReward { get; } = new UnityEvent<float>();
        
        private int lastTaskId = -1;
        private bool alreadyRewarded;
        
        // Called by CommunicationManager when robot takes an action
        public void CheckReward(int taskId, PepperController.AgentAction action, float distance)
        {
            if (!IsEnabled) return;
            if (taskId == lastTaskId && alreadyRewarded) return;
            
            // Reset for new task
            if (taskId != lastTaskId)
            {
                lastTaskId = taskId;
                alreadyRewarded = false;
            }
            
            float reward = CalculateReward(taskId, action, distance);
            OnReward?.Invoke(reward);
            alreadyRewarded = true;
            
            Debug.Log($"[AutoReward] {reward} for task {taskId} action {action}");
        }
        
        private float CalculateReward(int taskId, PepperController.AgentAction action, float distance)
        {
            // Task ID mapping (from your system)
            // 2 = Handshake, 7 = Wave, 6 = Talk
            
            switch (taskId)
            {
                case 2: return action == PepperController.AgentAction.HandShake ? correctReward : wrongPenalty;
                case 7: return action == PepperController.AgentAction.Wave ? correctReward : wrongPenalty;
                case 6: return action == PepperController.AgentAction.Talk ? correctReward : wrongPenalty;
                default:
                    // Default behavior: look if close, do nothing if far
                    if (distance <= interactionDistance)
                        return action == PepperController.AgentAction.Look ? correctReward : -0.1f;
                    else
                        return action == PepperController.AgentAction.DoNothing ? 0.001f: -0.1f;
            }
        }
        
        public void Reset()
        {
            lastTaskId = -1;
            alreadyRewarded = false;
        }
    }
}