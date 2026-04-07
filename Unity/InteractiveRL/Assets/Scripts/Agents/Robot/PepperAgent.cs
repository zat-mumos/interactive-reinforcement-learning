using Managers;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

namespace Agents.Robot
{
    public class PepperAgent : Agent
    {
        // ── Inspector ─────────────────────────────────────────────────────────
        [Header("References")] [SerializeField]
        private PepperController pepperController;

        [SerializeField] private CommunicationManager communicationManager;

        [Header("Episode Limits")] [SerializeField]
        private int maxDecisionSteps = 400;

        [SerializeField] private float maxEpisodeDurationSeconds = 60f;

        private float episodeStartTime;
        private int stepCount;

        private void Start()
        {
            if (pepperController == null)
                pepperController = GetComponent<PepperController>();

            if (communicationManager == null)
                communicationManager = FindFirstObjectByType<CommunicationManager>();
        }

        public override void OnEpisodeBegin()
        {
            episodeStartTime = Time.time;
            stepCount = 0;

            communicationManager?.ResetSimulation();
            communicationManager?.ResetRewardGate();

            Debug.Log("[PepperAgent] Episode started.");
        }

        public override void CollectObservations(VectorSensor sensor)
        {
            if (communicationManager == null)
            {
                sensor.AddObservation(new float[18]); // safe padding
                return;
            }

            // [0-4] Pepper state (one-hot, 5 values)
            sensor.AddOneHotObservation((int)communicationManager.CurrentPepperState, 5);

            // [5-12] Current NPC task ID (one-hot, 8 values)
            sensor.AddOneHotObservation(communicationManager.CurrentNPCTaskId, 8);

            // [13] Normalized distance to human
            sensor.AddObservation(Mathf.Clamp01(communicationManager.CurrentDistance / 10f));

            // [14-15] Handshake flags
            sensor.AddObservation(communicationManager.IsHandshakeInProgress ? 1f : 0f);
            sensor.AddObservation(communicationManager.CanHandshake ? 1f : 0f);

            // Total: 5 + 8 + 1 + 2 + 2 = 18
        }

        public override void OnActionReceived(ActionBuffers actionBuffers)
        {
            if (communicationManager == null) return;

            var action = (PepperController.AgentAction)actionBuffers.DiscreteActions[0];
            communicationManager.ExecutePepperAction(action);

            stepCount++;

            // Small per-step penalty to encourage finishing quickly.
            // Skipped in VR mode — the human trainer controls all reward signals.
            if (!communicationManager.IsVRMode)
                AddReward(-0.001f);

            // Episode termination checks
            if (stepCount >= maxDecisionSteps)
                EndEpisodeWithReason("Max steps reached");
            else if (Time.time - episodeStartTime >= maxEpisodeDurationSeconds)
                EndEpisodeWithReason("Max duration reached");
        }

        public override void Heuristic(in ActionBuffers actionsOut)
        {
            // Keyboard override for manual testing
            var d = actionsOut.DiscreteActions;
            d[0] = 0; // default: DoNothing

            if (Input.GetKey(KeyCode.Alpha1) || Input.GetKey(KeyCode.Keypad1)) d[0] = 0;
            if (Input.GetKey(KeyCode.Alpha2) || Input.GetKey(KeyCode.Keypad2)) d[0] = 1;
            if (Input.GetKey(KeyCode.Alpha3) || Input.GetKey(KeyCode.Keypad3)) d[0] = 2;
            if (Input.GetKey(KeyCode.Alpha4) || Input.GetKey(KeyCode.Keypad4)) d[0] = 3;
            if (Input.GetKey(KeyCode.Alpha5) || Input.GetKey(KeyCode.Keypad5)) d[0] = 4;
        }

        // ── Public helpers ────────────────────────────────────────────────────

        public void EndEpisodeWithReason(string reason)
        {
            Debug.Log($"[PepperAgent] Episode ended — {reason} | " +
                      $"Steps: {stepCount} | " +
                      $"Time: {(Time.time - episodeStartTime):F1}s | " +
                      $"Total reward: {GetCumulativeReward():F3}");
            EndEpisode();
        }

        public void SetCommunicationManager(CommunicationManager manager)
        {
            communicationManager = manager;
        }
    }
}