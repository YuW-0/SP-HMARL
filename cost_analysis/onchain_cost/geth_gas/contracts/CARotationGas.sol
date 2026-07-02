// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.20;

contract NARotationGas {
    uint256 public Threshold;
    uint256 public votingQuorum;
    uint256 public candidateSupportThreshold;
    uint256 public maxTerm = 10;
    uint256 public currentTermCount = 0;
    uint256 public termSubmittedCount = 0;

    address payable[] public NAs;
    string[] public NAsPK;

    mapping(address => bool) public termSubmitted;
    mapping(address => string) public termResult;
    uint256 public emergencyRequestCount = 0;
    bool public emergencyRotationActive = false;
    mapping(address => bool) public emergencyRequested;

    address payable[] public allNAs;
    mapping(address => bool) public isRegisteredNA;
    mapping(address => string) public naPK;
    mapping(address => bool) public lowReputationCAs;
    mapping(address => bool) public maliciousCAs;

    struct Vote {
        address[] candidates;
        int256[] qValues;
    }

    mapping(address => Vote) private votes;
    address[] public voters;
    bool public votingPhase = true;
    bool public finalized = false;

    event NAsUpdated(address payable[] newNAs, string[] newNAsPK, uint256 newMaxTerm);
    event TermResultSubmitted(address indexed na, string result);
    event EmergencyRotationRequested(address indexed na, uint256 totalRequests);
    event EmergencyRotationActivated(uint256 totalRequests);
    event NARegistered(address indexed na, string pk);
    event VoteSubmitted(address indexed voter, address[] candidates, int256[] qValues);
    event VoteViolation(address indexed voter);
    event CAMarkedLowReputation(address ca);
    event CAMarkedMalicious(address ca);
    event VotingFinalized(uint256 voterCount, uint256 quorum);

    constructor(address payable[] memory initialNAs, string[] memory initialPKs) {
        Threshold = initialNAs.length;
        votingQuorum = (Threshold * 2) / 3 + 1;
        candidateSupportThreshold = Threshold / 2 + 1;
        require(initialPKs.length == Threshold, "NAsPK length must match Threshold");
        NAs = initialNAs;
        NAsPK = initialPKs;
        for (uint256 i = 0; i < Threshold; i++) {
            address payable naAddr = NAs[i];
            allNAs.push(naAddr);
            isRegisteredNA[naAddr] = true;
            naPK[naAddr] = NAsPK[i];
        }
    }

    function isCurrentNA(address who) public view returns (bool) {
        for (uint256 i = 0; i < Threshold; i++) {
            if (NAs[i] == who) return true;
        }
        return false;
    }

    function submitTermResult(string memory result) public {
        require(isCurrentNA(msg.sender), "only current NA can submit");
        require(!termSubmitted[msg.sender], "already submitted");
        require(currentTermCount >= (maxTerm - 1) * Threshold, "term not ending yet");
        termSubmitted[msg.sender] = true;
        termResult[msg.sender] = result;
        termSubmittedCount++;
        emit TermResultSubmitted(msg.sender, result);
    }

    function updateNAsAndTerm(address payable[] memory newNAs, string[] memory newNAsPK, uint256 newMaxTerm) public {
        require(isCurrentNA(msg.sender), "only current NA can trigger update");
        require(currentTermCount >= (maxTerm - 1) * Threshold, "term not ending yet");
        require(termSubmittedCount >= votingQuorum, "term result quorum not reached");
        require(newNAs.length == Threshold, "newNAs length must match Threshold");
        require(newNAsPK.length == Threshold, "NAsPK length must match Threshold");
        require(newMaxTerm > 0, "maxTerm must be positive");

        address payable[] memory oldNAs = NAs;
        for (uint256 i = 0; i < Threshold; i++) {
            termSubmitted[oldNAs[i]] = false;
            termResult[oldNAs[i]] = "";
            emergencyRequested[oldNAs[i]] = false;
        }

        NAs = newNAs;
        NAsPK = newNAsPK;
        currentTermCount = 0;
        maxTerm = newMaxTerm;
        termSubmittedCount = 0;
        emergencyRequestCount = 0;
        emergencyRotationActive = false;
        _resetVotingState();

        emit NAsUpdated(newNAs, newNAsPK, newMaxTerm);
    }

    function requestEmergencyRotation() public {
        require(!emergencyRotationActive, "emergency rotation already active");
        require(isCurrentNA(msg.sender), "only current NA can request emergency rotation");
        require(!maliciousCAs[msg.sender], "malicious CA cannot request");
        require(!emergencyRequested[msg.sender], "already requested");
        emergencyRequested[msg.sender] = true;
        emergencyRequestCount += 1;
        emit EmergencyRotationRequested(msg.sender, emergencyRequestCount);

        uint256 required = (Threshold * 2) / 3 + 1;
        if (emergencyRequestCount >= required) {
            _activateEmergencyRotation();
        }
    }

    function _activateEmergencyRotation() internal {
        if (emergencyRotationActive) {
            return;
        }
        emergencyRotationActive = true;
        for (uint256 i = 0; i < Threshold; i++) {
            termSubmitted[NAs[i]] = false;
            termResult[NAs[i]] = "";
        }
        termSubmittedCount = 0;
        currentTermCount = (maxTerm - 1) * Threshold;
        emit EmergencyRotationActivated(emergencyRequestCount);
    }

    function registerNA(address payable naAddr, string memory pk) public {
        require(isCurrentNA(msg.sender), "only current NA can register");
        require(bytes(pk).length != 0, "pk required");
        if (!isRegisteredNA[naAddr]) {
            allNAs.push(naAddr);
            isRegisteredNA[naAddr] = true;
        }
        naPK[naAddr] = pk;
        emit NARegistered(naAddr, pk);
    }

    function incCurrentTermCount(uint256 n) public {
        currentTermCount += n;
    }

    function submitVote(address[] memory candidates, int256[] memory qValues) public {
        require(isCurrentNA(msg.sender), "only current NA can vote");
        require(!maliciousCAs[msg.sender], "malicious CA cannot vote");
        require(votingPhase, "voting phase closed");
        require(candidates.length == Threshold, "candidate list must contain five CAs");
        require(candidates.length == qValues.length, "candidates and qValues length mismatch");
        require(votes[msg.sender].candidates.length == 0, "already voted");

        for (uint256 i = 0; i < candidates.length; i++) {
            require(candidates[i] != address(0), "zero candidate");
            require(isRegisteredNA[candidates[i]], "candidate not registered");
            require(!lowReputationCAs[candidates[i]], "cannot vote for low reputation CA");
            require(!maliciousCAs[candidates[i]], "cannot vote for malicious CA");
            for (uint256 j = 0; j < i; j++) {
                require(candidates[j] != candidates[i], "duplicate candidate");
            }
        }

        votes[msg.sender] = Vote(candidates, qValues);
        voters.push(msg.sender);
        emit VoteSubmitted(msg.sender, candidates, qValues);

        if (voters.length >= votingQuorum) {
            finalizeVoting();
        }
    }

    function finalizeVoting() internal {
        require(votingPhase, "voting not active");
        require(voters.length >= votingQuorum, "voting quorum not reached");
        votingPhase = false;
        finalized = true;
        emit VotingFinalized(voters.length, votingQuorum);

        address[] memory allCandidates = collectUniqueCandidates();
        bool[] memory violated = new bool[](voters.length);

        for (uint256 i = 0; i < allCandidates.length; i++) {
            address candidate = allCandidates[i];
            int256[] memory qValuesForCandidate = getAllQValuesForCandidate(candidate);
            if (qValuesForCandidate.length == 0) continue;

            int256 median = calculateMedian(qValuesForCandidate);
            uint256 tolerance = abs(median) / 10;

            for (uint256 j = 0; j < voters.length; j++) {
                (bool submitted, int256 voterQ) = getVoterQForCandidate(voters[j], candidate);
                if (submitted && absDiff(voterQ, median) > tolerance) {
                    violated[j] = true;
                }
            }
        }

        for (uint256 i = 0; i < voters.length; i++) {
            if (violated[i]) {
                _markVoteViolation(voters[i]);
            }
        }

        selectNewNAs();
    }

    function collectUniqueCandidates() internal view returns (address[] memory) {
        address[] memory temp = new address[](voters.length * Threshold);
        uint256 count = 0;
        for (uint256 i = 0; i < voters.length; i++) {
            Vote storage vote = votes[voters[i]];
            for (uint256 j = 0; j < vote.candidates.length; j++) {
                address cand = vote.candidates[j];
                bool exists = false;
                for (uint256 k = 0; k < count; k++) {
                    if (temp[k] == cand) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    temp[count] = cand;
                    count++;
                }
            }
        }
        address[] memory result = new address[](count);
        for (uint256 i = 0; i < count; i++) {
            result[i] = temp[i];
        }
        return result;
    }

    function getVoterQForCandidate(address voter, address candidate)
        internal
        view
        returns (bool submitted, int256 qValue)
    {
        Vote storage vote = votes[voter];
        for (uint256 i = 0; i < vote.candidates.length; i++) {
            if (vote.candidates[i] == candidate) {
                return (true, vote.qValues[i]);
            }
        }
        return (false, 0);
    }

    function getAllQValuesForCandidate(address candidate) internal view returns (int256[] memory) {
        int256[] memory qValues = new int256[](voters.length);
        uint256 count = 0;
        for (uint256 i = 0; i < voters.length; i++) {
            (bool submitted, int256 q) = getVoterQForCandidate(voters[i], candidate);
            if (submitted) {
                qValues[count] = q;
                count++;
            }
        }
        int256[] memory result = new int256[](count);
        for (uint256 i = 0; i < count; i++) {
            result[i] = qValues[i];
        }
        return result;
    }

    function calculateMedian(int256[] memory arr) internal pure returns (int256) {
        if (arr.length == 0) return 0;
        int256[] memory sortedArr = sort(arr);
        uint256 mid = sortedArr.length / 2;
        if (sortedArr.length % 2 == 0) {
            return (sortedArr[mid - 1] + sortedArr[mid]) / 2;
        } else {
            return sortedArr[mid];
        }
    }

    function sort(int256[] memory arr) internal pure returns (int256[] memory) {
        int256[] memory result = new int256[](arr.length);
        for (uint256 i = 0; i < arr.length; i++) {
            result[i] = arr[i];
        }
        for (uint256 i = 0; i < result.length; i++) {
            for (uint256 j = i + 1; j < result.length; j++) {
                if (result[i] > result[j]) {
                    int256 temp = result[i];
                    result[i] = result[j];
                    result[j] = temp;
                }
            }
        }
        return result;
    }

    function selectNewNAs() internal {
        address[] memory candidates = collectUniqueCandidates();
        address[] memory eligible = new address[](candidates.length);
        uint256[] memory supportCounts = new uint256[](candidates.length);
        int256[] memory medianQValues = new int256[](candidates.length);
        uint256 eligibleCount = 0;
        uint256 requiredSupport = candidateSupportThreshold;

        for (uint256 i = 0; i < candidates.length; i++) {
            if (lowReputationCAs[candidates[i]] || maliciousCAs[candidates[i]]) {
                continue;
            }
            uint256 support = 0;
            for (uint256 j = 0; j < voters.length; j++) {
                (bool submitted, ) = getVoterQForCandidate(voters[j], candidates[i]);
                if (submitted) {
                    support++;
                }
            }
            if (support >= requiredSupport) {
                eligible[eligibleCount] = candidates[i];
                supportCounts[eligibleCount] = support;
                medianQValues[eligibleCount] = calculateMedian(getAllQValuesForCandidate(candidates[i]));
                eligibleCount++;
            }
        }

        require(eligibleCount >= Threshold, "insufficient majority-supported candidates");

        for (uint256 i = 0; i < eligibleCount; i++) {
            for (uint256 j = i + 1; j < eligibleCount; j++) {
                if (_ranksBefore(
                    medianQValues[j],
                    supportCounts[j],
                    eligible[j],
                    medianQValues[i],
                    supportCounts[i],
                    eligible[i]
                )) {
                    (eligible[i], eligible[j]) = (eligible[j], eligible[i]);
                    (supportCounts[i], supportCounts[j]) = (supportCounts[j], supportCounts[i]);
                    (medianQValues[i], medianQValues[j]) = (medianQValues[j], medianQValues[i]);
                }
            }
        }

        address payable[] memory newNAs = new address payable[](Threshold);
        string[] memory newNAsPK = new string[](Threshold);
        for (uint256 t = 0; t < Threshold; t++) {
            address candidate = eligible[t];
            newNAs[t] = payable(candidate);
            string memory pk = naPK[candidate];
            require(bytes(pk).length != 0, "candidate PK missing");
            newNAsPK[t] = pk;
        }
        updateNAsAndTerm(newNAs, newNAsPK, maxTerm);
    }

    function _ranksBefore(
        int256 qA,
        uint256 supportA,
        address candidateA,
        int256 qB,
        uint256 supportB,
        address candidateB
    ) internal pure returns (bool) {
        if (qA != qB) return qA > qB;
        if (supportA != supportB) return supportA > supportB;
        return uint160(candidateA) < uint160(candidateB);
    }

    function _markVoteViolation(address voter) internal {
        emit VoteViolation(voter);
        if (!lowReputationCAs[voter]) {
            lowReputationCAs[voter] = true;
            emit CAMarkedLowReputation(voter);
        } else if (!maliciousCAs[voter]) {
            maliciousCAs[voter] = true;
            emit CAMarkedMalicious(voter);
        }
    }

    function _resetVotingState() internal {
        for (uint256 i = 0; i < voters.length; i++) {
            delete votes[voters[i]];
        }
        delete voters;
        votingPhase = true;
        finalized = false;
    }

    function abs(int256 value) internal pure returns (uint256) {
        require(value != type(int256).min, "int256 min unsupported");
        return uint256(value < 0 ? -value : value);
    }

    function absDiff(int256 a, int256 b) internal pure returns (uint256) {
        return a >= b ? uint256(a - b) : uint256(b - a);
    }
}
