// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.20;

contract TDSNA_CertificateRef {
    // Certificate type constants: 1 = data storage certificate, 2 = data access certificate
    uint256 constant kindDataStorageCertificate = 1;
    uint256 constant kindDataAccessCertificate = 2;

    // Data access types
    string constant accessTypeRead = "READ";
    string constant accessTypeDel = "DEL";
    string constant accessTypeUpdate = "UPDATE";
    // ---------------------- Request handling module
    // Global system threshold; initialized to the number of NAs in the contract constructor
    uint256 public Threshold=5;

    // Get the threshold value
    function getThreshold() public view returns (uint256) {
        return Threshold;
    }

    address payable[5] public NAs=[
        payable(0xb952c28b5f63Ac983662C4c7EDdbEEA86162d3a8),
        payable(0x50BB5Fbbc02c69B2E133d39fd5F0E6E5Db297A10),
        payable(0x981ba6c681e196B38c65A73573b62Cf43FcCee16),
        payable(0x20339fBE40A1e20b603EEcd57397445a7764ad89),
        payable(0x31602EeBdc7B1489a29e64394C3F24E75B4F3D76)
    ]; // Addresses of each NA on the blockchain
    string[] public NAsPK=[
        '0x5a98ee5aab2f41685fdf482ef5bb91dc91d5a2b82b90106c4df4957d333b1f6cefe41a901a0478e8d12dde2ad62f1c941ece8e5b51836f8c700d5e5e6682ab53',
        '0xfe81243a4bebb360878b072589ded6bef9ddcc6b8dfa89598c6e4d7ca353036223393311dc31b5929dfad453152454be085704e9dcf1dc65e049a3df26b2022a',
        '0x0c60e8cfa00bcd46554e2c93c93673aeae3bb107fa4d784cb7b6e7cf790c519f4345dcc0f0a91840856395e3801643129133202037807db5f9bc0454916d4700',
        '0x735fa3ecb356457fd46701814bc17827cc443e076e3328566cc9e88ea9c68136325118f25e8930ae072d3930393d70fd087d2b5d6faf8dff44b778b267c5bfc3',
        '0x31ba30d9158c9641ccdeb24be4daf122fc0c4e81403ce6340d953f140e29f18692c8e12dea0ab28f1e20a492ad59e1e3b0353a67d2e5a94a63e4d84681d4638c' 
    ]; // NA public keys used for signature verificationstring[] public NAsPK; // NA public keys used for signature verification
    // ========== Term management ==========
    // Global max term (number of times each NA should execute, x)
    uint256 public maxTerm = 10;
    // Total processed count in the current term (unified across all NAs; target is maxTerm * Threshold)
    uint256 public currentTermCount = 0;

    // Term update event (emitted after anyone calls updateNAsAndTerm)
    event NAsUpdated(address payable[5] newNAs, string[] newNAsPK, uint256 newMaxTerm);
    // Term result submission event (NA submits its off-chain computation result)
    event TermResultSubmitted(address indexed na, string result);
    // (Old NA submission results are no longer archived on-chain during term transitions)

    // Records whether each NA has submitted its off-chain computation result in the current term (collected before term ends)
    mapping(address => bool) public termSubmitted;
    // Stores results submitted by NAs (for audit or on-chain verification)
    mapping(address => string) public termResult;
    // Count of submitted results
    uint256 public termSubmittedCount = 0;
    // Counts how many times each address was nominated as a new NA (current round)
    mapping(address => uint256) public naNominateCount;
    // Temporarily stores all nominated NA addresses in this round (deduplicated)
    address[] public nominatedCandidates;
    // address public SP=0xB3B9b90946bCdA98cEd57ae980A622d0C2d8e910; // Storage service provider
    // string public SPpubKey='0xad3ff041c27501df1e968d4c2f45e5569fc0a3befc052a34e07c52fd9c962201e6a6dae66c992935f201f68bfc86287f83d9de2d7460819aa8309e1dcb8a1914'; // Storage provider public key, used for key sharing
    address public SP=0xB3B9b90946bCdA98cEd57ae980A622d0C2d8e910;
    string public SPpubKey='';
    uint256 public SPNum=1; // Number of storage service providers
    // Constructor initializes NA addresses and threshold; threshold equals the number of NAs
    // constructor(
    //     address payable[] memory _NAs,
    //     string[] memory _NAsPK,
    //     address _SP,
    //     string memory _SPpubKey
    // ) {
    //     Threshold = _NAs.length;
    //     NAs = _NAs;
    //     NAsPK = _NAsPK;
    //     SP = _SP;
    //     SPpubKey = _SPpubKey;
    //     SPNum = 1;
    // }
    // Data sharing request struct
    struct DataSharingRequest {
        uint256 serialNumber; // Request serial number
        address requestor; // Requestor address
        uint256 _kindOfCertificate; // Requested certificate type
        uint256 _dataSize; // Requested data storage size
        uint256 amount; // Request amount
        string _extension; // Request extension message
    }
    DataSharingRequest[] public DataSharingRequests; // Request list; globally visible
    uint256 public DataSharingRequestsNum; // Number of requests
    mapping(uint256 => bool) public DataSharingRequestsHandled; // Records whether a request has been handled

    mapping(uint256 => string) public DataSharingRequestAggrSigns; // Aggregated signature for each request

    // NA partial signature and parameters
    struct PatialSigAndParam {
        string R;
        string s;
    }
    // Partial signature set returned by NAs for a request
    mapping(uint256 => mapping(address => PatialSigAndParam)) public PatialSigAndParams;

    // ---------------------------- Event logging section ----------------------------------------
    // User data sharing request event
    event dataSharingRequestEvt(
        address indexed requestor,
        uint256 _kindOfCertificate,
        uint256 _dataSize,
        uint256 amount,
        string _extension
    );

    // // Get unhandled request event
    // event getUnhandledRequestsEvt(address indexed requestor);
    // event getAndSaveCAorSPRespEvt(uint256 indexed rspSerialNumber);

    // 1. Data sharing user functionality
    // 1.1 User data sharing request function -- creates a data sharing request (user must provide: certificate type, amount value, data size, extension field)
    // External callers use web3 to simulate user input; web3 validates that data size and amount match
    function sendDataSharingRequest(
        uint256 _kindOfCertificate,
        uint256 _dataSize,
        string memory _extension
    ) public payable returns (bool, uint256) {
        // [DEPRECATED] Legacy single-step request entry is disabled; use commit() → reveal() two-step flow instead
        revert("deprecated: use commit() then reveal()");
        /* --- legacy body preserved for reference ---
        require(
            _kindOfCertificate == kindDataStorageCertificate ||
                _kindOfCertificate == kindDataAccessCertificate,
            "invalid kind of Certificate"
        );
        require(_dataSize > 0, "invalid size of data");
        require(msg.value > 0, "invalid value");
        DataSharingRequests.push(
            DataSharingRequest(
                DataSharingRequestsNum,
                address(msg.sender),
                _kindOfCertificate,
                _dataSize,
                msg.value,
                _extension
            )
        );
        DataSharingRequestsHandled[DataSharingRequestsNum] = false;
        DataSharingRequestsNum++;
        emit dataSharingRequestEvt(
            address(msg.sender),
            _kindOfCertificate,
            _dataSize,
            msg.value,
            _extension
        );
        return (true, DataSharingRequestsNum - 1);
        --- end legacy body --- */
    }

    // Trusted NA retrieves the latest unhandled data sharing request; returns whether an unhandled request exists and its serial number
    function getUnhandledRequests() public view returns (bool, uint256) {
        bool t = false;
        // Verify the current address is an NA
        for (uint256 i = 0; i < Threshold; i++) {
            if (NAs[i] == address(msg.sender)) {
                t = true;
                break;
            }
        }
        // Search for unhandled requests
        for (uint256 i = 0; i < DataSharingRequestsNum; i++) {
            if (DataSharingRequestsHandled[i] == false && revealedRequest[i]) {
                return (true, i);
            }
        }
        return (false, 0);//?
    }

    // Get request content by serial number
    function getDataSharingRequest(uint256 serialNumber)
        public
        view
        returns (DataSharingRequest memory)
    {
        return DataSharingRequests[serialNumber];
    }

    // Mark request as handled
    function setDataSharingRequestsHandled(uint256 serialNumber) public {
        require(
            address(msg.sender) == 0x36f8919fBaC57F562763f4731319cA859EE8cF89,
            "invalid caller"
        );
        DataSharingRequestsHandled[serialNumber] = true;
    }

    // After NA processes a request, generate a partial signature for the request
    function sendPatialSigAndParam(
        uint256 _serialNumber,
        string memory _R,
        string memory _s
    ) public {
        bool sender = false;
        // Check whether the caller is an NA set during contract initialization
        for (uint256 i = 0; i < Threshold; i++) {
            if (NAs[i] == msg.sender) {
                sender = true;
                break;
            }
        }
        require(sender, "invalid caller");
        require(revealedRequest[_serialNumber], "request not from reveal path");
        // ========== Term count check (only counts sendPatialSigAndParam calls) ==========
        // Counting logic: each NA must execute maxTerm times, totaling maxTerm * Threshold
        require(currentTermCount < maxTerm * Threshold, "NA term quota exceeded; call updateNAsAndTerm to refresh NAs and term");
        // Increment global counter
        currentTermCount += 1;

        // Save partial signature parameters
        // PatialSigAndParams[_serialNumber][msg.sender] looks up the PatialSigAndParam value for the requestor address in the hash table keyed by serial number _serialNumber
        PatialSigAndParams[_serialNumber][msg.sender] = PatialSigAndParam(
            _R,
            _s
        );
    }

    // Get NA signature parameters
    function getRequestSig(uint256 _serialNumber)
        public
        view
        returns (string memory R, string memory s)
    {
        R = PatialSigAndParams[_serialNumber][NAs[0]].R;
        for (uint256 i; i < Threshold; i++) {
            string memory sig = PatialSigAndParams[_serialNumber][NAs[i]].s;
            s = strConcat(s, sig);
            s = strConcat(s, ",");
        }
    }

    // String concatenation
    function strConcat(string memory _a, string memory _b)
        internal
        pure
        returns (string memory)
    {
        bytes memory _ba = bytes(_a);
        bytes memory _bb = bytes(_b);
        string memory ret = new string(_ba.length + _bb.length);
        bytes memory bret = bytes(ret);
        uint256 k = 0;
        for (uint256 i = 0; i < _ba.length; i++) bret[k++] = _ba[i];
        for (uint256 i = 0; i < _bb.length; i++) bret[k++] = _bb[i];
        return string(ret);
    }

    // DSU sends the aggregated signature to the contract
    function sendAggregateSign(uint256 serialNum, string memory _aggregateSign)
        public
    {
        bool caller = false;
        // Check whether the caller is the request sender
        if (DataSharingRequests[serialNum].requestor == msg.sender) {
            caller = true;
        }
        require(caller, "invalid caller");
        DataSharingRequestAggrSigns[serialNum] = _aggregateSign;
    }

    // View the aggregated signature for a request
    function getDataSharingRequestAggrSigns(uint256 _serialNum)
        public
        view
        returns (string memory)
    {
        return DataSharingRequestAggrSigns[_serialNum];
    }

    // ---------------------------- Entity structure section ----------------------------------------
    // Effective time period
    struct EffectiveTime {
        uint256 start; // Effective start time
        uint256 end; // Expiration time
    }

    // Data-related content
    struct Data {
        uint256 amount; // Prepaid amount from data sharer in wei
        uint256 dataSize; // Stored data size in bytes
    }

    // DataStorageCertificate struct
    struct DataSharingCertificate {
        uint256 serialNumber; // Certificate serial number
        string algOfsign; // Hash algorithm for certificate digest and Schnorr algorithm (SHA256, used to hash the original certificate digest, then sign with private key)
        uint256 kindOfCertificate; // Certificate type
        address[5] issuers; // List of issuer NA addresses
        uint256 signedTimestamp; // Certificate issuance timestamp
        EffectiveTime et; // Effective time period
        address requestor; // Data sharing requestor address
        uint256 requestSerialNumber; // Data sharing request serial number
        string dataStorageAddress; // Storage address allocated by the storage server for the data sharer /storage/userid
        string aggrSignature; // Schnorr aggregated signature
        Data data; // Data-related content
        string extension; // Extension message in JSON
    }
    DataSharingCertificate[] public DSCs;
    uint256 public DSCNum; // Number of certificates

    // DataAccessCertificate struct
    struct DataAccessCertificate {
        uint256 serialNumber; // Certificate serial number
        string algOfsign; // Hash algorithm for certificate digest (SHA256, used to hash the original certificate digest, then sign with private key)
        uint256 kindOfCertificate; // Certificate type
        uint256 issuerDSCserialNumber; // Serial number of the data storage certificate owned by the data access certificate issuer
        uint256 signedTimestamp; // Certificate issuance timestamp
        EffectiveTime et; // Effective time period
        address requestor; // Data access requestor address
        string dataStorageAddress; // Storage address allocated by the storage server for the data sharer /storage/userid
        string signature; // Issuer signature
        string accessType; // Access operation: read, update, del
        //string encKey; // Encrypted data decryption key
        Data data; // Data-related content
        string extension; // Extension message in JSON
    }
    DataAccessCertificate[] public DACs;
    uint256 public DACnum; // Number of data access certificates

    // Certificate revocation list; each data storage certificate has a corresponding revocation list
    // A revocation list is created when a certificate is put on-chain; users can modify it, and each modification requires a signature
    struct CRL {
        // Revocation list
        uint256 CRLserialNumber; // Revocation list serial number
        uint256 DSCserialNumber; // Data storage certificate serial number corresponding to this revocation list
        uint256[10] RevokeDACs; // Serial numbers of revoked data access certificates
        uint256 RevokeDACNum; // Current count of revoked data access certificates
        string[10] signatures; // Issuer signatures; one signature per DAC serial number to be revoked
        uint256 signatureNum; // Current count of revocation signatures
    }
    CRL[] public CRLs; // Certificate revocation lists; globally visible
    uint256 public CRLsNum; // Number of certificate revocation lists

    // System user
    struct User {
        address id; // User address
        uint256[5] dataStorageCertificateID; // Certificate IDs owned by the user
        uint256 dataStorageCertificateNum; // Number of DSCs owned by the user
        uint256[10] dataAccessCertificatesID; // Certificates issued by the user
        uint256 dataAccessCertificateNum; // Number of DACs issued by the user
        //CRL crl; // Revocation list owned by the user
    }
    User[] public Users; // System user list
    uint256 public UsersNum; // Number of system users

    // On-chain stored data storage certificate
    struct OnChainDSC {
        uint256 serialNumber; // Certificate serial number
        string hashVale; // Hash after certificate serial number
    }
    OnChainDSC[] public OnChainDSCs; // On-chain certificate list
    uint256 public OnChainDSCNum; // Number of on-chain certificates

    // On-chain stored data access certificate
    struct OnChainDAC {
        uint256 serialNumber; // Certificate serial number
        string hashVale; // Hash after certificate serial number
    }
    OnChainDAC[] public OnChainDACs; // On-chain certificate list
    uint256 public OnChainDACNum; // Number of on-chain certificates

    // ========== Anti-Squatting: Commit-Reveal + EIP-712 + Deposit (appended state) ==========

    bytes32 private constant DOMAIN_TYPEHASH =
        keccak256("EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)");
    bytes32 private constant COMMIT_INTENT_TYPEHASH =
        keccak256("CommitIntent(bytes32 commitment,uint256 nonce,uint256 expiry)");
    bytes32 public immutable DOMAIN_SEPARATOR;

    address payable public protocolTreasury;

    struct CommitSlot {
        bytes32 commitment;
        uint256 revealDeadlineBlock;
        uint256 commitBlock;
        uint256 depositWei;
        bool active;
    }
    mapping(address => CommitSlot) public activeCommit;
    mapping(address => uint256) public userNonces;
    mapping(bytes32 => address) public contentOwner;
    mapping(uint256 => bool) public revealedRequest;

    event Committed(address indexed user, bytes32 commitment, uint256 deadline, uint256 deposit);
    event Revealed(address indexed user, bytes32 indexed contentHash, uint256 serial, uint256 kind);
    event ExpiredSwept(address indexed holder, uint256 forfeited, address treasury);

    constructor(address payable _protocolTreasury) {
        require(_protocolTreasury != address(0), "zero treasury");
        protocolTreasury = _protocolTreasury;
        DOMAIN_SEPARATOR = keccak256(abi.encode(
            DOMAIN_TYPEHASH,
            keccak256(bytes("TDSNA_CertificateRef")),
            keccak256(bytes("1")),
            block.chainid,
            address(this)
        ));
    }

    // address public SP; // Storage service provider
    // string public SPpubKey; // Storage provider public key, used for key sharing
    // uint256 public SPNum; // Number of storage service providers

    // Constructor initializes service provider address and count
    // constructor(address _SP, string memory _SPpubKey) {
    //     SP = _SP;
    //     SPpubKey = _SPpubKey;
    //     SPNum = 1;
    // }

    // ---------------------------- Event logging section ----------------------------------------
    // User data sharing request event
    // event dataSharingRequestEvt(
    //     address indexed requestor,
    //     uint256 _kindOfCertificate,
    //     uint256 _dataSize,
    //     uint256 amount,
    //     string _extension
    // );
    // // Get unhandled request event
    // event getUnhandledRequestsEvt(address indexed requestor);
    // event getAndSaveCAorSPRespEvt(uint256 indexed rspSerialNumber);

    // ---------------------------- Functional module functions ----------------------------------------

    // Internal decentralized contract function processes CA and storage server responses to generate data sharing certificates
    function GenDSC(uint256 _start, uint256 _end) public {
        require(
            // address(msg.sender) == 0x36f8919fBaC57F562763f4731319cA859EE8cF89,
            address(msg.sender) == 0x1F5F5145932b386Da5c6b9f0027360Fe9Fe99411,
            "invalid caller"
        );

        bool res;
        uint256 _serialNumber;
        (res, _serialNumber) = getUnhandledRequests();
        require(res, "no unhandled request");
        require(revealedRequest[_serialNumber], "request not from reveal path");
        // Construct certificate
        // Aggregated signature address

        // Aggregate effective time
        EffectiveTime memory et = EffectiveTime(_start, _end);

        // Store data-related content
        Data memory data = Data(
            DataSharingRequests[_serialNumber].amount,// Prepaid amount from data sharer in wei
            DataSharingRequests[_serialNumber]._dataSize// Stored data size in bytes
        );
        // Certificate structure
        DataSharingCertificate memory dsc = DataSharingCertificate(
            DSCNum,
            "Schnorr_Keccak256",
            1,
            [
                0xb952c28b5f63Ac983662C4c7EDdbEEA86162d3a8,
                0x50BB5Fbbc02c69B2E133d39fd5F0E6E5Db297A10,
                0x981ba6c681e196B38c65A73573b62Cf43FcCee16,
                0x20339fBE40A1e20b603EEcd57397445a7764ad89,
                0x31602EeBdc7B1489a29e64394C3F24E75B4F3D76
            ], // Data sharing requestor address
            _start,
            et,// Effective time period
            DataSharingRequests[_serialNumber].requestor,
            _serialNumber,
            strConcat(// Storage address allocated by the storage server for the data sharer /storage/userid
                "/storage/",
                toString(
                    abi.encodePacked(// Concatenates input parameters in order into a byte sequence without type length info or padding
                        DataSharingRequests[_serialNumber].requestor
                    )
                )
            ), // Data storage address, auto-generated by contract
            DataSharingRequestAggrSigns[_serialNumber], // Aggregated Schnorr signature
            data,
            DataSharingRequests[_serialNumber]._extension // Extension message content
        );

        // Store certificate locally
        DSCs.push(dsc);

        // Mark request as handled
        DataSharingRequestsHandled[_serialNumber] = true;

        // Store certificate revocation list locally
        // CRLs.push(crl);
        // CRLsNum++;

        // Store system user locally
        bool t = false; // Check whether the user already exists
        uint256 exitId = 0; // User ID in the user list
        for (uint256 i = 0; i < UsersNum; i++) {
            // User already exists
            if (Users[i].id == DataSharingRequests[_serialNumber].requestor) {
                t = true;
                exitId = i;
                break;
            }
        }
        // Add user if not already present
        if (t == false) {
            // Create a user
            // Certificate IDs owned by the user
            uint256[5] memory dataStorageCertificateID;
            dataStorageCertificateID[0] = DSCNum;

            // Certificates issued by the user
            uint256[10] memory dataAccessCertificatesID;

            // Revocation content
            // RevokeContent[5] memory RevokeContents;
            // // Generate revocation list
            // CRL memory crl = CRL(
            //     // Revocation list
            //     requestor, // Revocation list owner
            //     RevokeContents // Revocation list content
            // );

            // Add user with owned certificates
            Users.push(
                User(
                    DataSharingRequests[_serialNumber].requestor,
                    dataStorageCertificateID,
                    1,
                    dataAccessCertificatesID,
                    0
                    //crl
                )
            );
            UsersNum++;
        } else {
            // User already exists; add another dataStorageCertificateID for the user
            //User storage u = Users[exitId];
            Users[exitId].dataStorageCertificateNum++;
            Users[exitId].dataStorageCertificateID[
                Users[exitId].dataStorageCertificateNum - 1
            ] = DSCNum;
        }
        // Certificate count; current certificate ID is certificate count - 1
        DSCNum++;
        // Allocate only this request's fee to NAs (do not touch other placeholder deposits)
        uint256 fee = DataSharingRequests[_serialNumber].amount;
        uint256 share = fee / Threshold;
        for (uint256 i = 0; i < Threshold; i++) {
            NAs[i].transfer(share);
        }
    }

    // Get contract balance
    function getBalance() public view returns (uint256) {
        return address(this).balance;
    }

    // ========== Term and NA updates (public) ==========
    // Internal setter for maxTerm; callable only by internal contract functions
    function _setMaxTerm(uint256 _maxTerm) internal {
        require(_maxTerm > 0, "maxTerm must be positive");
        maxTerm = _maxTerm;
    }

    // Anyone can call to submit new NAs selected off-chain by DDQN, the NA public key list, and a new maxTerm.
    // This function replaces NAs, NAsPK, and resets currentTermCount to 0
    function isCurrentNA(address who) public view returns (bool) {
        for (uint256 i = 0; i < Threshold; i++) {
            if (NAs[i] == who) return true;
        }
        return false;
    }

    // On-chain record of off-chain computation results (e.g. DDQN output) submitted by current NAs
    // Only NAs in the current term can submit a result once
    // NA submits off-chain computation result (new NA list as comma-separated address string)
    function submitTermResult(string memory result) public {
        require(isCurrentNA(msg.sender), "only current NA can submit term result");
        require(!termSubmitted[msg.sender], "already submitted");
        termSubmitted[msg.sender] = true;
        termResult[msg.sender] = result;
        termSubmittedCount += 1;
        emit TermResultSubmitted(msg.sender, result);

        // Parse result string in format "0xabc...,0xdef...,0x123..."
        address[] memory newCandidates = parseAddressList(result);
        for (uint256 i = 0; i < newCandidates.length; i++) {
            address candidate = newCandidates[i];
            if (naNominateCount[candidate] == 0) {
                nominatedCandidates.push(candidate);
            }
            naNominateCount[candidate] += 1;
        }

        // Check whether term transition conditions are met
        if (currentTermCount >= (maxTerm - 1) * Threshold && termSubmittedCount >= Threshold) {
            // Organize mapping and select the top T NAs by vote count
            address payable[5] memory newNAs;
            string[] memory newNAsPK = new string[](Threshold);
            // Simple selection: find the highest vote count each iteration
            for (uint256 t = 0; t < Threshold; t++) {
                uint256 maxVotes = 0;
                address maxAddr = address(0);
                uint256 idx = 0;
                for (uint256 j = 0; j < nominatedCandidates.length; j++) {
                    address cand = nominatedCandidates[j];
                    if (naNominateCount[cand] > maxVotes) {
                        maxVotes = naNominateCount[cand];
                        maxAddr = cand;
                        idx = j;
                    }
                }
                require(maxAddr != address(0), "Not enough candidates");
                newNAs[t] = payable(maxAddr);
                // Look up public key
                bool found = false;
                for (uint256 k = 0; k < NAs.length; k++) {
                    if (NAs[k] == maxAddr) {
                        newNAsPK[t] = NAsPK[k];
                        found = true;
                        break;
                    }
                }
                require(found, "NA PK not found");
                // Set to 0 to prevent duplicate selection
                naNominateCount[maxAddr] = 0;
            }
            // Clear mapping and candidate array
            for (uint256 m = 0; m < nominatedCandidates.length; m++) {
                naNominateCount[nominatedCandidates[m]] = 0;
            }
            delete nominatedCandidates;
            // Automatically trigger term transition
            updateNAsAndTerm(newNAs, newNAsPK, maxTerm);
        }
    }

    // Utility: parse comma-separated address string into address[]
    function parseAddressList(string memory s) internal pure returns (address[] memory) {
        // Supports exactly 5 addresses with strict format: 0x...,0x...,0x...,0x...,0x...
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
        // Last address
        addrs[count] = parseAddress(slice(s, last, strBytes.length));
        return addrs;
    }

    // Utility: string slice
    function slice(string memory s, uint256 start, uint256 end) internal pure returns (string memory) {
        bytes memory strBytes = bytes(s);
        bytes memory result = new bytes(end - start);
        for (uint256 i = start; i < end; i++) {
            result[i - start] = strBytes[i];
        }
        return string(result);
    }

    // Utility: string to address
    function parseAddress(string memory s) internal pure returns (address) {
        bytes memory tmp = bytes(s);
        uint160 iaddr = 0;
        uint160 b1;
        uint160 b2;
        for (uint256 i = 2; i < 2 + 2 * 20; i += 2) {
            iaddr *= 256;
            b1 = uint160(uint8(tmp[i]));
            b2 = uint160(uint8(tmp[i + 1]));
            b1 = b1 >= 97 ? b1 - 87 : b1 >= 65 ? b1 - 55 : b1 - 48;
            b2 = b2 >= 97 ? b2 - 87 : b2 >= 65 ? b2 - 55 : b2 - 48;
            iaddr += (b1 << 4) + b2;
        }
        return address(iaddr);
    }

    // Update NAs and term: only allowed when the term is about to end (currentTermCount >= maxTerm - 1)
    // and all current NAs have submitted off-chain results; any NA in the current term may call to replace NAs
    function updateNAsAndTerm(address payable[5] memory newNAs, string[] memory newNAsPK, uint256 newMaxTerm) public {
        require(isCurrentNA(msg.sender), "only current NA can trigger update");
        // Trigger condition: term transition begins when (maxTerm - 1) * Threshold is reached
        require(currentTermCount >= (maxTerm - 1) * Threshold, "term not ending yet");
        // require all current NAs submitted their term result
        require(termSubmittedCount >= Threshold, "not all NAs submitted term results");

        require(newNAsPK.length == Threshold, "NAsPK length must match Threshold");
        require(newMaxTerm > 0, "maxTerm must be positive");

        // Before replacing NAs, clear old NA submission records (not archived on-chain)
        address payable[5] memory oldNAs = NAs;
        for (uint256 i = 0; i < Threshold; i++) {
            termSubmitted[oldNAs[i]] = false;
            termResult[oldNAs[i]] = "";
        }

        // Replace NAs and public keys
        NAs = newNAs;
        NAsPK = newNAsPK;
        // Reset term count and submission statistics
        currentTermCount = 0;
        _setMaxTerm(newMaxTerm);
        termSubmittedCount = 0;

        emit NAsUpdated(newNAs, newNAsPK, newMaxTerm);
    }

    // Put local data storage certificate on-chain
    function putDSConChain(string memory hash) public {
        // Get the serial number of the certificate currently being processed
        uint256 DSCserialNumber = DSCNum - 1;
        OnChainDSCs.push(OnChainDSC(DSCserialNumber, hash));
        OnChainDSCNum++;

        genCRL(DSCserialNumber);
    }

    // Generate CRL for the corresponding DSC
    function genCRL(uint256 DSCserialNumber) private {// Should be improved here using MPT
        uint256[10] memory RevokeDACs;
        string[10] memory signatures;
        CRLs.push(
            CRL(DSCserialNumber, DSCserialNumber, RevokeDACs, 0, signatures, 0)
        );
        CRLsNum++;
    }

    // Revoke DAC
    function revokeDAC(
        uint256 _CRLserialNumber,
        uint256 _revokeDACserialNumber,
        string memory _signature
    ) public {
        address msgSender = address(msg.sender);
        // Look up on-chain certificate ID, find the corresponding owner, and verify the caller owns the certificate
        // Verify _CRLserialNumber exists
        require(_CRLserialNumber < CRLsNum, "invalid _CRLserialNumber");
        // Verify _revokeDACserialNumber exists
        require(
            _revokeDACserialNumber < DACnum,
            "invalid _revokeDACserialNumber"
        );
        // Verify the calling user owns the certificate
        require(
            msgSender == DSCs[_CRLserialNumber].requestor,
            "invlid invoke user"
        );

        // Update revocation list content
        (CRLs[_CRLserialNumber].RevokeDACs)[
            CRLs[_CRLserialNumber].RevokeDACNum
        ] = _revokeDACserialNumber;
        (CRLs[_CRLserialNumber].signatures)[
            CRLs[_CRLserialNumber].signatureNum
        ] = _signature;

        CRLs[_CRLserialNumber].RevokeDACNum++;
        CRLs[_CRLserialNumber].signatureNum++;
    }

    // Check whether a DAC has been revoked
    function checkRevokeInfo(uint256 _DACserialNumber)
        public
        view
        returns (bool)
    {
        uint256 DSCserialNumber = DACs[_DACserialNumber].issuerDSCserialNumber;
        for (uint256 i = 0; i < CRLs[DSCserialNumber].RevokeDACNum; i++) {
            if ((CRLs[DSCserialNumber].RevokeDACs)[i] == _DACserialNumber) {
                return true;
            }
        }
        return false;
    }

    // Data sharing user generates a data access certificate for a data access user
    function genDAS(
        uint256[] memory uint256s,
        address _requestor,
        string[] memory strings
    ) public payable {
        // Get the data access user's public key (known accessor scenario), specified hash algorithm, certificate type (directly set to data access certificate), data storage certificate serial number
        // (simulates a known accessor: the sharer knows which data to share and fills in the data storage certificate serial number when generating the data access certificate)
        // Issuance time, effective time, sharer's own address, storage address (from the data sharing certificate), signature, access operation, encrypted data decryption key, data-related content, extension field

        // Parameter parsing
        address msgSender = address(msg.sender);
        // Check whether the corresponding data storage certificate is owned

        // Check whether the caller owns the certificate
        bool msgSenderHasCertificate = false;
        // Iterate on-chain stored certificate serial numbers and check for a match with _issuerDSCserialNumber
        for (uint256 i = 0; i < OnChainDSCNum; i++) {
            if (OnChainDSCs[i].serialNumber == uint256s[0]) {
                msgSenderHasCertificate = true;
            }
        }
        require(
            msgSenderHasCertificate,
            "No corresponding data sharing certificate exists"
        );

        // Verify the data storage certificate owner is the function caller
        require(
            DSCs[uint256s[0]].requestor == msgSender,
            "No certificate issuing qualification"
        );

        // Certificate issuance qualification verified

        // Generate data access certificate and store locally

        // Aggregate effective time
        EffectiveTime memory et = EffectiveTime(uint256s[1], uint256s[2]);

        // Store data-related content
        Data memory data = Data(msg.value, uint256s[3]);

        // Certificate structure
        // Store certificate locally
        DACs.push(
            DataAccessCertificate(
                DACnum,
                strings[0],
                kindDataAccessCertificate,
                uint256s[0],
                uint256s[1],
                et,// Effective time period
                _requestor,
                DSCs[uint256s[0]].dataStorageAddress,
                strings[1],
                strings[2],
                data,
                strings[3]
            )
        );

        // Store system user locally
        bool t = false; // Check whether the user already exists
        uint256 exitId = 0; // User ID in the user list
        for (uint256 i = 0; i < UsersNum; i++) {
            // User already exists
            if (Users[i].id == _requestor) {
                t = true;
                exitId = i;
                break;
            }
        }
        // Add user if not already present
        if (t == false) {
            // Create a user
            // Certificate IDs owned by the user
            uint256[5] memory dataStorageCertificateID;

            // Certificates issued by the user
            uint256[10] memory dataAccessCertificatesID;
            dataAccessCertificatesID[0] = DACnum;

            // Revocation content
            // RevokeContent[5] memory RevokeContents;
            // // Generate revocation list
            // CRL memory crl = CRL(
            //     // Revocation list
            //     requestor, // Revocation list owner
            //     RevokeContents // Revocation list content
            // );

            // Add user with owned certificates
            User memory user = User(
                _requestor,
                dataStorageCertificateID,
                0,
                dataAccessCertificatesID,
                1
                //crl
            );
            Users.push(user);
            UsersNum++;
        } else {
            // User exists
            // User already exists; add another dataStorageCertificateID for the user
            Users[exitId].dataAccessCertificateNum++;
            Users[exitId].dataAccessCertificatesID[
                Users[exitId].dataAccessCertificateNum - 1
            ] = DACnum;
        }
        DACnum++;
    }

    // Put local data sharing certificate on-chain
    function putDAConChain(string memory hash) public {
        // Get the serial number of the certificate currently being processed
        uint256 DACserialNumber = OnChainDACNum;
        OnChainDACs.push(OnChainDAC(DACserialNumber, hash));
        OnChainDACNum++;
    }

    // DAU transfers to DSU
    function DAUTransferToDSU(address payable _addr) public payable {
        _addr.transfer(msg.value);
    }

    // Address to string
    function toString(bytes memory data) internal pure returns (string memory) {
        bytes memory alphabet = "0123456789abcdef";

        bytes memory str = new bytes(2 + data.length * 2);
        str[0] = "0";
        str[1] = "x";
        for (uint256 i = 0; i < data.length; i++) {
            str[2 + i * 2] = alphabet[uint256(uint8(data[i] >> 4))];
            str[3 + i * 2] = alphabet[uint256(uint8(data[i] & 0x0f))];
        }
        return string(str);
    }

    // ========== Anti-Squatting Functions ==========

    /// @notice First transaction: submit commitment and pay deposit (deposit is the service fee; not refunded on successful reveal, converted to fee instead)
    function commit(bytes32 _commitment, uint256 _revealDeadlineBlock) external payable {
        require(_commitment != bytes32(0), "empty commitment");
        require(_revealDeadlineBlock > block.number, "deadline must be future block");
        require(msg.value > 0, "deposit required");
        require(!activeCommit[msg.sender].active, "existing active commit");

        activeCommit[msg.sender] = CommitSlot({
            commitment: _commitment,
            revealDeadlineBlock: _revealDeadlineBlock,
            commitBlock: block.number,
            depositWei: msg.value,
            active: true
        });

        emit Committed(msg.sender, _commitment, _revealDeadlineBlock, msg.value);
    }

    /// @notice Second transaction: reveal commitment, verify EIP-712 signature, create request record
    /// @dev Deposit remains in the contract as service fee after successful reveal (distributed to NAs by GenDSC), not refunded
    function reveal(
        bytes32 _contentHash,
        uint256 _kind,
        uint256 _dataSize,
        uint256 _amountWei,
        uint256 _salt,
        uint256 _revealDeadlineBlock,
        string memory _extension,
        uint8 _v, bytes32 _r, bytes32 _s
    ) external {
        CommitSlot storage slot = activeCommit[msg.sender];
        require(slot.active, "no active commit");
        require(block.number > slot.commitBlock, "reveal must wait one block");
        require(block.number <= slot.revealDeadlineBlock, "commit expired");

        // Finalized spec table A: recompute commitment
        bytes32 recomputed = keccak256(abi.encodePacked(
            msg.sender,
            _contentHash,
            _kind,
            _dataSize,
            _amountWei,
            _salt,
            _revealDeadlineBlock
        ));
        require(recomputed == slot.commitment, "commitment mismatch");
        require(_amountWei == slot.depositWei, "amount != deposit");
        require(_revealDeadlineBlock == slot.revealDeadlineBlock, "deadline mismatch");

        // Business validation
        require(
            _kind == kindDataStorageCertificate || _kind == kindDataAccessCertificate,
            "invalid kind"
        );
        require(_dataSize > 0, "invalid data size");

        // Finalized item §1: EIP-712 signature verification
        bytes32 structHash = keccak256(abi.encode(
            COMMIT_INTENT_TYPEHASH,
            recomputed,
            userNonces[msg.sender],
            _revealDeadlineBlock
        ));
        bytes32 digest = keccak256(abi.encodePacked("\x19\x01", DOMAIN_SEPARATOR, structHash));
        address signer = ecrecover(digest, _v, _r, _s);
        require(signer != address(0) && signer == msg.sender, "invalid EIP-712 signature");

        // Finalized item §3: content ownership lock (written only on reveal path)
        address existing = contentOwner[_contentHash];
        if (existing == address(0)) {
            contentOwner[_contentHash] = msg.sender;
        } else {
            require(existing == msg.sender, "contentHash owned by another");
        }

        // Checks-Effects-Interactions: clear placeholder slot first
        slot.active = false;
        slot.commitment = bytes32(0);
        slot.commitBlock = 0;
        slot.depositWei = 0;

        // Increment nonce (after all validations pass)
        userNonces[msg.sender]++;

        // Create DataSharingRequest (same structure as legacy path)
        uint256 serial = DataSharingRequestsNum;
        DataSharingRequests.push(DataSharingRequest(
            serial,
            msg.sender,
            _kind,
            _dataSize,
            _amountWei,
            _extension
        ));
        DataSharingRequestsHandled[serial] = false;
        revealedRequest[serial] = true;
        DataSharingRequestsNum++;

        emit Revealed(msg.sender, _contentHash, serial, _kind);
        emit dataSharingRequestEvt(msg.sender, _kind, _dataSize, _amountWei, _extension);
    }

    /// @notice Clean up expired placeholder: anyone can call; deposit is 100% forfeited to protocolTreasury
    function sweepExpiredCommit(address _holder) external {
        CommitSlot storage slot = activeCommit[_holder];
        require(slot.active, "no active commit");
        require(block.number > slot.revealDeadlineBlock, "not yet expired");

        uint256 forfeited = slot.depositWei;

        // Clear state before transfer (CEI)
        slot.active = false;
        slot.commitment = bytes32(0);
        slot.commitBlock = 0;
        slot.depositWei = 0;

        (bool ok, ) = protocolTreasury.call{value: forfeited}("");
        require(ok, "treasury transfer failed");

        emit ExpiredSwept(_holder, forfeited, protocolTreasury);
    }
}
