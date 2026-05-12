using Agents;
using Agents.NPC;
using Agents.Robot;
using Managers;
using TMPro;
using UnityEngine;

namespace UI
{
    public class DataDisplay : MonoBehaviour
    {
        public CommunicationManager communicationManager;
        public TextMeshProUGUI npcLogText;
        public TextMeshProUGUI pepperLogText;
        public TextMeshProUGUI feedbackText;
        public TextMeshProUGUI rewardText;

        void Start()
        {
            // Get references if not set in inspector
            if (communicationManager == null)
            {
                communicationManager = FindFirstObjectByType<CommunicationManager>();
            }

            // Display initial state
            UpdateDisplay();
        }

        void Update()
        {
            // Update display every frame
            UpdateDisplay();
        }

        private void UpdateDisplay()
        {
            if (!communicationManager)
                return;

            // Update NPC Display
            if (communicationManager.HumanTransform != null && npcLogText != null)
            {
                IHumanAgent person = communicationManager.HumanTransform.GetComponent<IHumanAgent>();
                string stateText = person.CurrentState.ToString();
                string taskText = person.CurrentTask != null ? person.CurrentTask.taskName : "None";

                // Color code the state
                string stateColor = GetNPCStateColor(person.CurrentState);

                // Apply color using rich text tags
                npcLogText.text = $"Person State: <color={stateColor}>{stateText}</color>\n" +
                                  $"Task: {taskText}";
            }

            // Update Pepper Display
            if (communicationManager.PepperController != null && pepperLogText != null)
            {
                PepperController pepper = communicationManager.PepperController;
                string stateText = pepper.CurrentState.ToString();
                string actionText = pepper.CurrentAction.ToString();

                // Color code the state
                string stateColor = GetPepperStateColor(pepper.CurrentState);

                // Apply color using rich text tags
                pepperLogText.text = $"Pepper State: <color={stateColor}>{stateText}</color>\n" + $"Action: {actionText}";
            }

            // Update Reward Display
            if (communicationManager.PepperAgent != null && rewardText != null)
            {
                float reward = communicationManager.PepperAgent.GetCumulativeReward();
                string rewardString = reward.ToString();
                if (reward > 0)
                    rewardString = "+" + rewardString;

                // Color code the state
                string stateColor = GetFeedbackColor(reward);

                // Apply color using rich text tags
                rewardText.text = $"Cumulative Reward: \n <color={stateColor}>{rewardString}</color>";
            }

            // Update Feedback Display
            if (feedbackText != null)
            {
                float keyboardFeedback = communicationManager.CurrentFeedback;
                string feedbackString = keyboardFeedback.ToString();
                if (keyboardFeedback > 0)
                    feedbackString = "+" + feedbackString;

                // Color code the state
                string stateColor = GetFeedbackColor(keyboardFeedback);

                // Apply color using rich text tags
                feedbackText.text = $"Last Feedback: <color={stateColor}>{feedbackString}</color>";
            }    
        }

        private string GetNPCStateColor(NPCController.NPCState state)
        {
            return state switch
            {
                NPCController.NPCState.Idle => "#D3D3D3" // gray
                ,
                NPCController.NPCState.WaitingBetweenTasks => "#D3D3D3" // gray
                ,
                NPCController.NPCState.MovingToTask => "#FFFF00" // yellow
                ,
                NPCController.NPCState.PerformingTask => "#00FF00" // green
                ,
                NPCController.NPCState.SearchingForTarget => "#FFA500" // orange
                ,
                NPCController.NPCState.Transitioning => "#0000FF" // blue
                ,
                _ => "#FFFFFF"
            };
        }

        private string GetPepperStateColor(PepperController.PepperState state)
        {
            return state switch
            {
                PepperController.PepperState.Idle => "#D3D3D3" // gray
                ,
                PepperController.PepperState.Looking => "#00FFFF" // cyan
                ,
                PepperController.PepperState.Waving => "#FF00FF" // magenta
                ,
                PepperController.PepperState.Handshaking => "#0000FF" // blue
                ,
                PepperController.PepperState.PerformingAction => "#FFFF00" // yellow
                ,
                _ => "#FFFFFF"
            };
        }

        private string GetFeedbackColor(float feedback)
        {
            return feedback switch
            {
                > 0 => "#00FF00",
                < 0 => "#FFA500",
                _ => "#D3D3D3"
            };
        }
    }
}