// SPDX-License-Identifier: GPL-3.0
pragma solidity >=0.7.0 <0.9.0;

contract NARotation {
    uint256 public Threshold = 5;
    uint256 public constant VOTING_QUORUM = 4;
    uint256 public constant CANDIDATE_SUPPORT_THRESHOLD = 3;
    uint256 public maxTerm = 10;
    uint256 public currentTermCount = 0;
    uint256 public termSubmittedCount = 0;
    address payable[5] public NAs = [
        payable(0xb952c28b5f63Ac983662C4c7EDdbEEA86162d3a8),
        payable(0x50BB5Fbbc02c69B2E133d39fd5F0E6E5Db297A10),
        payable(0x981ba6c681e196B38c65A73573b62Cf43FcCee16),
        payable(0x20339fBE40A1e20b603EEcd57397445a7764ad89),
        payable(0x31602EeBdc7B1489a29e64394C3F24E75B4F3D76)
    ];
    string[] public NAsPK = [
        '0x5a98ee5aab2f41685fdf482ef5bb91dc91d5a2b82b90106c4df4957d333b1f6cefe41a901a0478e8d12dde2ad62f1c941ece8e5b51836f8c700d5e5e6682ab53',
        '0xfe81243a4bebb360878b072589ded6bef9ddcc6b8dfa89598c6e4d7ca353036223393311dc31b5929dfad453152454be085704e9dcf1dc65e049a3df26b2022a',
        '0x0c60e8cfa00bcd46554e2c93c93673aeae3bb107fa4d784cb7b6e7cf790c519f4345dcc0f0a91840856395e3801643129133202037807db5f9bc0454916d4700',
        '0x735fa3ecb356457fd46701814bc17827cc443e076e3328566cc9e88ea9c68136325118f25e8930ae072d3930393d70fd087d2b5d6faf8dff44b778b267c5bfc3',
        '0x31ba30d9158c9641ccdeb24be4daf122fc0c4e81403ce6340d953f140e29f18692c8e12dea0ab28f1e20a492ad59e1e3b0353a67d2e5a94a63e4d84681d4638c'
    ];
    mapping(address => bool) public termSubmitted;
    mapping(address => string) public termResult;
    mapping(address => uint256) public naNominateCount;
    address[] public nominatedCandidates;
    uint256 public emergencyRequestCount = 0;
    bool public emergencyRotationActive = false;
    mapping(address => bool) public emergencyRequested;
    address payable[] public allNAs;
    mapping(address => bool) public isRegisteredNA;
    mapping(address => string) public naPK;

    // Added low-reputation CA and malicious CA flags.
    mapping(address => bool) public lowReputationCAs;
    mapping(address => bool) public maliciousCAs;

    // Added vote-related state.
    struct Vote {
        address[] candidates;
        int256[] qValues;
    }
    mapping(address => Vote) private votes;
    address[] public voters;
    bool public votingPhase = true;
    bool public finalized = false;

    event NAsUpdated(address payable[5] newNAs, string[] newNAsPK, uint256 newMaxTerm);
    event TermResultSubmitted(address indexed na, string result);
    event EmergencyRotationRequested(address indexed na, uint256 totalRequests);
    event EmergencyRotationActivated(uint256 totalRequests);
    event NARegistered(address indexed na, string pk);
    // Added voting events.
    event VoteSubmitted(address indexed voter, address[] candidates, int256[] qValues);
    event VoteViolation(address indexed voter);
    event CAMarkedLowReputation(address ca);
    event CAMarkedMalicious(address ca);
    event VotingFinalized(uint256 voterCount, uint256 quorum);

    constructor() {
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

        if (voters.length >= VOTING_QUORUM) {
            finalizeVoting();
        }
    }

    function updateNAsAndTerm(address payable[5] memory newNAs, string[] memory newNAsPK, uint256 newMaxTerm) public {
        require(isCurrentNA(msg.sender), "only current NA can trigger update");
        require(currentTermCount >= (maxTerm - 1) * Threshold, "term not ending yet");
        require(termSubmittedCount >= VOTING_QUORUM, "term result quorum not reached");
        require(newNAsPK.length == Threshold, "NAsPK length must match Threshold");
        require(newMaxTerm > 0, "maxTerm must be positive");
        address payable[5] memory oldNAs = NAs;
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

    function submitTermResult(string memory result) public {
        require(isCurrentNA(msg.sender), "only current NA can submit");
        require(!termSubmitted[msg.sender], "already submitted");
        require(currentTermCount >= (maxTerm - 1) * Threshold, "term not ending yet");
        termSubmitted[msg.sender] = true;
        termResult[msg.sender] = result;
        termSubmittedCount++;
        emit TermResultSubmitted(msg.sender, result);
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
        for (uint256 j = 0; j < nominatedCandidates.length; j++) {
            naNominateCount[nominatedCandidates[j]] = 0;
        }
        delete nominatedCandidates;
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

    function parseAddressList(string memory s) internal pure returns (address[] memory) {
        address[] memory addrs = new address[](5);
        bytes memory strBytes = bytes(s);
        uint256 last = 0;
        uint256 count = 0;
        for (uint256 i = 0; i < strBytes.length; i++) {
            if (strBytes[i] == ',') {
                addrs[count] = parseAddress(slice(s, last, i));
                count++;
                last = i + 1;
            }
        }
        addrs[count] = parseAddress(slice(s, last, strBytes.length));
        return addrs;
    }

    function slice(string memory s, uint256 start, uint256 end) internal pure returns (string memory) {
        bytes memory strBytes = bytes(s);
        require(end <= strBytes.length, "slice: end out of bounds");
        require(start < end, "slice: invalid range");
        bytes memory result = new bytes(end - start);
        for (uint256 i = start; i < end; i++) {
            result[i - start] = strBytes[i];
        }
        return string(result);
    }

    function parseAddress(string memory s) internal pure returns (address) {
        bytes memory tmp = bytes(s);
        // Validate length: must be 42 characters (0x + 40 hex).
        require(tmp.length == 42, "Invalid address format: must be 42 chars (0x + 40 hex)");
        // Validate the 0x prefix.
        require(tmp[0] == '0' && (tmp[1] == 'x' || tmp[1] == 'X'), "Address must start with 0x");
        
        uint160 iaddr = 0;
        for (uint256 i = 2; i < 42; i++) {
            uint8 b = uint8(tmp[i]);
            uint8 v;
            if (b >= 97 && b <= 102) v = b - 87;      // a-f
            else if (b >= 65 && b <= 70) v = b - 55;  // A-F
            else if (b >= 48 && b <= 57) v = b - 48;  // 0-9
            else revert("Invalid hex character");
            iaddr = (iaddr << 4) | v;
        }
        return address(iaddr);
    }

    // ====== Test helper: manually increment currentTermCount ======
    function incCurrentTermCount(uint256 n) public {
        currentTermCount += n;
    }

    function finalizeVoting() internal {
        require(votingPhase, "voting not active");
        require(voters.length >= VOTING_QUORUM, "voting quorum not reached");
        votingPhase = false;
        finalized = true;
        emit VotingFinalized(voters.length, VOTING_QUORUM);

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
        address[] memory temp = new address[](voters.length * 5); // Maximum of five candidates per voter.
        uint256 count = 0;
        for (uint256 i = 0; i < voters.length; i++) {
            Vote memory vote = votes[voters[i]];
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
        Vote memory vote = votes[voter];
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
        // Keep only the populated portion.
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
        uint256 requiredSupport = CANDIDATE_SUPPORT_THRESHOLD;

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

        address payable[5] memory newNAs;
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
