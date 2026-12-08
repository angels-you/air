package section

/*
Constants Generator
Help to auto-generated correct constants for lists
Martin Prestone (c) 2024
github.com/monopolly

Struct options (first // line)
name=Status   Named type for constants: type Status int. Package funcs get type prefix: StatusIndex(), StatusValid(), so many lists can live in one package
type=string   Constants type: int (default), int8..int64, uint..uint64, string
#simple       Constants only, no functions
#up           Uppercase golang names: NEW instead of New
#index        Additional int constants StatusIndexNew, StatusIndexActive... (from 1)
#swift        Create .swift enum next to .go file

Field options (after // on field line)
any.string    Value can be any string: sensor.alarm.* > SensorAlarmAny, sensor.> > SensorAll, $SYS.REQ.PING > SysReqPing
"a b//c"      Quoted value if it has spaces or //
_             Skip value (reserves iota position)
iota=100      Start new const block from this value (int types)
name{}        Replace string value. Ex: art // name{artwork}
go{}          Replace golang const name. Ex: art // go{ArtList}
title{}       Title() for field. Ex: title{Real Estate}. Golang name if not set
desc{}        Desc() for field. Ex: desc{Asset is on sale}. Desc() is generated only if any field has desc{}
list{}        List() []string for field. Ex: list{geoid, country}
#tag          Group by tag. Ex: #virtual > IsVirtual() bool, Virtual() bool, StatusVirtualIndexes()
@tag          Same as #tag
key{int}      Custom func. Ex: code{401} > Code() int
key{text}     Custom func. Ex: label{Nice code} > Label() string
key{bool}     Custom func. Ex: paid{true} > Paid() bool
@key=value    Same as key{value}, value without spaces. Ex: @code=401

Custom funcs: key is capitalized (code{} > Code()), type is int if all values are numbers,
bool if all values are true/false, otherwise string. Missing values return 0 / "" / false.

Golang names: words split by any non letter/digit, * > Any, > > All, {id} > Id,
UPPER words kept (BEMT) unless whole value is upper ($SYS.REQ > SysReq), #up > SENSOR_ALARM_ANY.

Generated functions
(Type) String() string           String value
(Type) Title() string            title{}, golang name if not set
TypeValidIndexType(v Type) bool  Is value known
(Type) Valid() bool              Is value known
TypeValid(v string) bool         Is raw string a known value
TypeIndexes() []Type             All values
*/
type Type string

const (
	Intro        = Type("intro")        //iota=1 // Opening section
	Verse        = Type("verse")        //Main lyrical section
	Bridge       = Type("bridge")       //Contrasting musical section
	Chorus       = Type("chorus")       //Main recurring section
	Pre          = Type("pre")          //Transition from verse to chorus
	Outro        = Type("outro")        //Closing section
	Instrumental = Type("instrumental") //Instrumental passage
	Solo         = Type("solo")         //Featured solo performance
	Break        = Type("break")        //Musical break
	Silence      = Type("silence")      //Silent section
	Unknown      = Type("unknown")      //Unidentified section
)

func (a Type) String() string {
	switch a {
	case Intro:
		return "intro"
	case Verse:
		return "verse"
	case Bridge:
		return "bridge"
	case Chorus:
		return "chorus"
	case Pre:
		return "pre"
	case Outro:
		return "outro"
	case Instrumental:
		return "instrumental"
	case Solo:
		return "solo"
	case Break:
		return "break"
	case Silence:
		return "silence"
	case Unknown:
		return "unknown"
	default:
		return ""
	}
}

func (a Type) Title() string {
	switch a {
	case Intro:
		return "Intro"
	case Verse:
		return "Verse"
	case Bridge:
		return "Bridge"
	case Chorus:
		return "Chorus"
	case Pre:
		return "Pre"
	case Outro:
		return "Outro"
	case Instrumental:
		return "Instrumental"
	case Solo:
		return "Solo"
	case Break:
		return "Break"
	case Silence:
		return "Silence"
	case Unknown:
		return "Unknown"
	default:
		return ""
	}
}

func TypeValidIndexType(v Type) bool {
	switch v {
	case Intro, Verse, Bridge, Chorus, Pre, Outro, Instrumental, Solo, Break, Silence, Unknown:
		return true
	default:
		return false
	}
}

func (a Type) Valid() bool {
	return TypeValidIndexType(a)
}

func TypeValid(v string) bool {
	switch Type(v) {
	case Intro, Verse, Bridge, Chorus, Pre, Outro, Instrumental, Solo, Break, Silence, Unknown:
		return true
	default:
		return false
	}
}

func TypeIndexes() []Type {
	return []Type{Intro, Verse, Bridge, Chorus, Pre, Outro, Instrumental, Solo, Break, Silence, Unknown}
}
