using Unity.MLAgents;
using UnityEngine;

namespace Agents.Robot
{
    /// <summary>
    /// Requests a new decision (and, optionally, an action) from the attached
    /// Agent on a fixed cadence of Academy steps - independent of any
    /// gameplay-side gating such as "only when Pepper is Idle" or "only when
    /// the human's task changes".
    /// </summary>
    [RequireComponent(typeof(Agent))]
    [AddComponentMenu("Pepper/Periodic Decision Requester")]
    public class PeriodicDecisionRequester : MonoBehaviour
    {
        [Tooltip("Number of Academy steps between decisions. 1 = request a new decision every step. " +
                 "This should match (or be close to) whatever cadence train.py/run_trained_agent.py " +
                 "expect - remember every decision step is one env.step() on the Python side.")]
        [Range(1, 50)]
        [SerializeField]
        private int decisionPeriod = 5;

        [Tooltip("If true, RequestAction() is called on Academy steps that are not decision steps, " +
                 "so Pepper keeps repeating its last chosen action in between decisions " +
                 "(mirrors ML-Agents' built-in 'Take Actions Between Decisions').")]
        [SerializeField]
        private bool takeActionsBetweenDecisions = true;

        [Tooltip("Offsets which step in the cycle this agent decides on, based on the GameObject's " +
                 "instance ID. Useful if you ever have multiple Pepper agents in the same scene and " +
                 "don't want them all requesting decisions on the exact same Academy step.")]
        [SerializeField]
        private bool offsetByInstanceId = false;

        private Agent agent;
        private int stepOffset;

        private void Awake()
        {
            agent = GetComponent<Agent>();
            if (agent == null)
                Debug.LogError($"[PeriodicDecisionRequester] No Agent component found on {gameObject.name}.");

            stepOffset = offsetByInstanceId ? gameObject.GetInstanceID() : 0;
        }

        private void OnEnable()
        {
            Academy.Instance.AgentPreStep += MakeRequests;
        }

        private void OnDisable()
        {
            if (Academy.IsInitialized)
                Academy.Instance.AgentPreStep -= MakeRequests;
        }

        private void MakeRequests(int academyStepCount)
        {
            if (agent == null) return;

            // Use unsigned modulo so a negative offset (from a negative
            // instance ID) still lands in [0, decisionPeriod).
            var cyclePosition = ((academyStepCount + stepOffset) % decisionPeriod + decisionPeriod) % decisionPeriod;

            if (cyclePosition == 0)
            {
                agent.RequestDecision();
            }
            else if (takeActionsBetweenDecisions)
            {
                agent.RequestAction();
            }
        }
    }
}
