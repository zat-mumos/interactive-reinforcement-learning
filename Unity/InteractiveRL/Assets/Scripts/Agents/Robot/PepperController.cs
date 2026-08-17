using System.Collections;
using UnityEngine;
using UnityEngine.Events;

namespace Agents.Robot
{
    public class PepperController : MonoBehaviour
    {
        [Header("References")] [SerializeField]
        private PepperAnimationController animationController;

        [SerializeField] private Transform headBone;

        [Header("Look Settings")] [SerializeField]
        private float headRotationSpeed = 5f;

        [SerializeField] private float lookAtDuration = 3f;

        [Header("Handshake Settings")] [SerializeField]
        private float handshakeAttemptDelay = 2f;

        [SerializeField] private float handshakeReachDistance = 2f;

        [Header("State Events")] public UnityEvent<PepperState> onStateChanged;
        public UnityEvent<AgentAction> onActionPerformed;

        public enum AgentAction
        {
            DoNothing = 0,
            Talk = 1,
            Look = 2,
            Wave = 3,
            HandShake = 4
        }

        public enum PepperState
        {
            Idle,
            Looking,
            Waving,
            Handshaking,
            PerformingAction
        }

        private PepperState currentState = PepperState.Idle;

        public PepperState CurrentState
        {
            get => currentState;
            set
            {
                if (currentState == value) return;
                currentState = value;
                onStateChanged?.Invoke(currentState);
            }
        }

        public AgentAction CurrentAction { get; private set; }
        
        // Cosmetic looking is kept separated from actual looking state
        private Transform currentLookTarget;
        private float lookEndTime;
        private bool isLookingCosmetic;

        private void Start()
        {
            onStateChanged ??= new UnityEvent<PepperState>();
            onActionPerformed ??= new UnityEvent<AgentAction>();

            if (animationController == null)
                animationController = GetComponent<PepperAnimationController>();

            if (animationController == null)
                Debug.LogError("[Pepper] PepperAnimationController not found!");

            CurrentState = PepperState.Idle;
        }

        private void Update()
        {
            UpdateHeadLook();
        }

        // Purely cosmetic: rotates headBone toward whatever DoLook() last targeted
        private void UpdateHeadLook()
        {
            if (!isLookingCosmetic) return;

            if (Time.time < lookEndTime && currentLookTarget != null && headBone != null)
            {
                var direction = currentLookTarget.position - headBone.position;
                if (direction.sqrMagnitude > 0.0001f)
                {
                    var targetRotation = Quaternion.LookRotation(direction);
                    headBone.rotation = Quaternion.Slerp(
                        headBone.rotation, targetRotation,
                        Time.deltaTime * headRotationSpeed);
                }
            }
            else
            {
                isLookingCosmetic = false;
                currentLookTarget = null;
            }
        }

        //Execute a single agent action. Called by CommunicationManager.
        public void ExecuteAction(AgentAction action)
        {
            CurrentAction = action;
            CurrentState = PepperState.PerformingAction;
            onActionPerformed?.Invoke(action);

            switch (action)
            {
                case AgentAction.Talk:
                    DoTalk();
                    break;

                case AgentAction.Look:
                    DoLookAction();
                    break;

                case AgentAction.Wave:
                    // Cosmetic head-turn toward the person while waving.
                    DoLook();
                    DoWave();
                    break;

                case AgentAction.HandShake:
                    StartCoroutine(DoHandshake());
                    break;

                case AgentAction.DoNothing:
                    CurrentState = PepperState.Idle;
                    break;

                default:
                    Debug.LogWarning($"[Pepper] Unhandled action: {action}");
                    CurrentState = PepperState.Idle;
                    break;
            }
        }

        public void StopLooking()
        {
            isLookingCosmetic = false;
            currentLookTarget = null;
        }

        private void DoTalk()
        {
            animationController?.PlayIdle();
            Debug.Log("[Pepper] Talking");
            CurrentState = PepperState.Idle;
        }

        // The Look ML action: turns the head (cosmetic) AND owns the Looking
        // state for lookAtDuration seconds, then reverts to Idle
        private void DoLookAction()
        {
            if (DoLook())
            {
                CurrentState = PepperState.Looking;
                Debug.Log("[Pepper] Looking");
                StartCoroutine(ResetAfterAnimation(PepperState.Looking, lookAtDuration));
            }
            else
            {
                CurrentState = PepperState.Idle;
            }
        }

        // head-turn toward the nearest person.
        // Returns false if there's nobody to look at.
        private bool DoLook()
        {
            var target = FindNearestPersonHead();
            if (target != null)
            {
                currentLookTarget = target;
                isLookingCosmetic = true;
                lookEndTime = Time.time + lookAtDuration;
                return true;
            }

            currentLookTarget = null;
            isLookingCosmetic = false;
            return false;
        }

        private void DoWave()
        {
            animationController?.PlayWave();
            Debug.Log("[Pepper] Waving");
            CurrentState = PepperState.Waving;
            StartCoroutine(ResetAfterAnimation(PepperState.Waving, 1.5f));
        }

        private IEnumerator DoHandshake()
        {
            animationController?.PlayTryHandshake();
            Debug.Log("[Pepper] Attempting handshake…");
            CurrentState = PepperState.Handshaking;

            var nearestPerson = FindNearestPerson();
            yield return new WaitForSeconds(handshakeAttemptDelay);

            if (nearestPerson != null &&
                Vector3.Distance(transform.position, nearestPerson.position) < handshakeReachDistance)
            {
                animationController?.PlayHandshake();
                Debug.Log("[Pepper] Handshake successful!");
            }
            else
            {
                Debug.LogWarning("[Pepper] Too far to complete handshake.");
                animationController?.PlayIdle();
                CurrentState = PepperState.Idle;
            }

            StartCoroutine(ResetAfterAnimation(PepperState.Handshaking, 1.5f));
        }

        // reset used by Wave, Handshake and Look.
        // go back to Idle after `delay` seconds, unless something else already changed the state
        private IEnumerator ResetAfterAnimation(PepperState stateToReset, float delay)
        {
            yield return new WaitForSeconds(delay);
            if (CurrentState == stateToReset)
                CurrentState = PepperState.Idle;
        }

        //Returns the "HeadPosition" child of the nearest tagged Person.
        private Transform FindNearestPersonHead()
        {
            var person = FindNearestPerson();
            return person != null ? person.Find("HeadPosition") : null;
        }

        private Transform FindNearestPerson()
        {
            var people = GameObject.FindGameObjectsWithTag("Person");
            if (people.Length == 0)
            {
                Debug.LogWarning("[Pepper] No GameObjects tagged 'Person' found.");
                return null;
            }

            Transform closest = null;
            float minDist = float.MaxValue;

            foreach (var p in people)
            {
                float d = Vector3.Distance(transform.position, p.transform.position);
                if (d < minDist)
                {
                    minDist = d;
                    closest = p.transform;
                }
            }

            return closest;
        }

        public string StateDescription() => CurrentState switch
        {
            PepperState.Idle => "Idle",
            PepperState.Looking => "Looking at target",
            PepperState.Waving => "Waving",
            PepperState.Handshaking => "Handshaking",
            PepperState.PerformingAction => "Performing action",
            _ => "Unknown"
        };
    }
}